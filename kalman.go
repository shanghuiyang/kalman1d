package kalman1d

import (
	"math"
)

// Package kalman1d provides a small 1D Kalman filter implementation designed for
// distance measurements such as ultrasonic ranging.
//
// Model
//
// It uses a constant-velocity (CV) state model with a 2D state:
//
//   x = [position, velocity]^T
//
// where position is typically in centimeters (cm), and velocity in cm/s.
//
// Time update (prediction) assumes unknown acceleration, modeled as white noise
// with standard deviation SigmaA (units: cm/s^2). This results in the standard
// CV process noise covariance Q(dt).
//
// Measurement update assumes you measure position directly:
//
//   z = position + noise
//
// with measurement noise standard deviation SigmaZ (units: cm).
//
// Outliers
//
// The filter supports simple innovation gating (N-sigma gating). If the absolute
// innovation |y| exceeds GateNSigma*sqrt(S), the measurement is treated as an
// outlier and the measurement noise R is inflated by OutlierInflation before
// updating. This makes the update "soft" (small Kalman gain) rather than
// completely ignoring the sample.
//
// Notes
//
// - All values are float64.
// - The filter is NOT concurrency-safe.
// - Call Update(z, dt) sequentially for each sample; it performs predict+update.
//
// Naming
//
// The type name is kept as Kalman1D even though the internal state is 2D
// (position+velocity). "1D" refers to the 1D tracked quantity (distance).
//
// Kalman1D implements a 1D constant-velocity Kalman filter.
type Kalman1D struct {
	// x is the internal state: [position, velocity].
	x [2]float64

	// P is the state covariance matrix (2x2). It is kept symmetric.
	P [2][2]float64

	// sigmaA is the process noise standard deviation (acceleration), units: (pos units)/s^2.
	// For centimeters, sigmaA is in cm/s^2.
	sigmaA float64

	// sigmaZ is the measurement noise standard deviation, units: position units (e.g. cm).
	sigmaZ float64

	// gateNSigma is the N-sigma gate for innovation gating.
	// If gateNSigma <= 0, gating is disabled.
	// Typical values: 3.0 ~ 4.0.
	gateNSigma float64

	// outlierInflation inflates measurement noise R when a sample is gated as an outlier.
	// Values < 1 are treated as 1.
	outlierInflation float64
}

// Config defines filter parameters and initial state.
//
// Units
//
// If you use centimeters:
// - InitX: cm
// - InitV: cm/s
// - InitPosVar: cm^2
// - InitVelVar: (cm/s)^2
// - SigmaA: cm/s^2
// - SigmaZ: cm
type Config struct {
	// Initial state: position and velocity.
	InitX float64
	InitV float64

	// Initial covariance variances (must be >= 0).
	// Larger values mean you are less confident about the initial state.
	InitPosVar float64
	InitVelVar float64

	// Noise parameters (standard deviation, must be >= 0).
	SigmaA float64 // process noise std (acceleration)
	SigmaZ float64 // measurement noise std (position)

	// GateNSigma is the N-sigma outlier gate. <=0 disables gating.
	GateNSigma float64

	// OutlierInflation is the factor used to inflate measurement noise R when gated.
	// Must be >= 1. Typical values: 10~1000.
	OutlierInflation float64
}

// DefaultConfig returns a reasonable starting configuration.
//
// You should tune SigmaZ/SigmaA/GateNSigma (and possibly initial variances) for
// your sensor and vehicle dynamics.
func DefaultConfig() *Config {
	return &Config{
		InitX:            0,
		InitV:            0,
		InitPosVar:       200,
		InitVelVar:       2000,
		SigmaA:           150,
		SigmaZ:           3,
		GateNSigma:       3.5,
		OutlierInflation: 100,
	}
}

// NewFilter creates a 1D constant-velocity Kalman filter from config.
//
// Any non-finite values are sanitized. Variances are clamped to >= 0.
// OutlierInflation is clamped to >= 1.
func NewFilter(cfg *Config) *Kalman1D {
	initPosVar := cfg.InitPosVar
	initVelVar := cfg.InitVelVar
	if initPosVar < 0 {
		initPosVar = 0
	}
	if initVelVar < 0 {
		initVelVar = 0
	}

	outlierInflation := cfg.OutlierInflation
	if !(outlierInflation >= 1) || math.IsNaN(outlierInflation) || math.IsInf(outlierInflation, 0) {
		outlierInflation = 1
	}

	k := &Kalman1D{
		x:                [2]float64{cfg.InitX, cfg.InitV},
		P:                [2][2]float64{{initPosVar, 0}, {0, initVelVar}},
		sigmaA:           clampNonNegFinite(cfg.SigmaA),
		sigmaZ:           clampNonNegFinite(cfg.SigmaZ),
		gateNSigma:       cfg.GateNSigma,
		outlierInflation: outlierInflation,
	}
	return k
}

// SetOutlierInflation sets the inflation factor applied to measurement noise R when gated.
//
// factor should be >= 1 (typical 10~1000). Values < 1 are treated as 1.
func (k *Kalman1D) SetOutlierInflation(factor float64) {
	if !(factor >= 1) || math.IsNaN(factor) || math.IsInf(factor, 0) {
		factor = 1
	}
	k.outlierInflation = factor
}

// Reset sets the filter state and covariance.
//
// initPosVar and initVelVar are variances and must be >= 0 (negative values are clamped to 0).
func (k *Kalman1D) Reset(initX, initV, initPosVar, initVelVar float64) {
	if initPosVar < 0 {
		initPosVar = 0
	}
	if initVelVar < 0 {
		initVelVar = 0
	}
	k.x = [2]float64{initX, initV}
	k.P = [2][2]float64{{initPosVar, 0}, {0, initVelVar}}
}

// predict runs the model prediction step with timestep dt (seconds).
func (k *Kalman1D) predict(dt float64) {
	if dt <= 0 || math.IsNaN(dt) || math.IsInf(dt, 0) {
		return
	}
	// State transition for constant-velocity:
	// F = [[1, dt],
	//      [0,  1]]
	// x = F * x
	x0 := k.x[0] + dt*k.x[1]
	x1 := k.x[1]
	k.x[0], k.x[1] = x0, x1

	// Process noise covariance for CV with white acceleration noise:
	// Q(dt) = sigmaA^2 * [[dt^4/4, dt^3/2],
	//                    [dt^3/2,  dt^2  ]]
	dt2 := dt * dt
	dt3 := dt2 * dt
	dt4 := dt2 * dt2
	q := k.sigmaA * k.sigmaA
	Q00 := q * (dt4 / 4.0)
	Q01 := q * (dt3 / 2.0)
	Q11 := q * (dt2)

	// P = F P F^T + Q
	P00 := k.P[0][0]
	P01 := k.P[0][1]
	P10 := k.P[1][0]
	P11 := k.P[1][1]

	// F*P
	FP00 := P00 + dt*P10
	FP01 := P01 + dt*P11
	FP10 := P10
	FP11 := P11

	// (F*P)*F^T
	// F^T = [[1,0],[dt,1]]
	newP00 := FP00 + FP01*dt
	newP01 := FP01
	newP10 := FP10 + FP11*dt
	newP11 := FP11

	// + Q
	k.P[0][0] = newP00 + Q00
	k.P[0][1] = newP01 + Q01
	k.P[1][0] = newP10 + Q01
	k.P[1][1] = newP11 + Q11
}

// Update performs a full Kalman cycle (predict + measurement update).
//
// Inputs
//
// - z: the measured position (e.g. ultrasonic distance).
// - dt: time since the previous sample, in seconds.
//
// Return value
//
// It returns the current estimated position after processing the sample.
//
// Behavior on invalid inputs
//
// - If dt is non-positive or not finite, the prediction step is skipped.
// - If z is NaN/Inf, the measurement update is skipped.
func (k *Kalman1D) Update(z float64, dt float64) float64 {
	k.predict(dt)

	if math.IsNaN(z) || math.IsInf(z, 0) {
		return k.x[0]
	}

	// Measurement model:
	// z = H * x + v, where H = [1, 0] (we measure position directly)
	// Innovation (residual): y = z - H*x = z - position
	y := z - k.x[0]

	// Innovation variance: S = H*P*H^T + R = P00 + R
	R := k.sigmaZ * k.sigmaZ
	S := k.P[0][0] + R
	S = clampMinPosFinite(S, 1e-12)

	std := math.Sqrt(S)

	// N-sigma gating: if |y| > gate * sqrt(S), treat as outlier and inflate R.
	gated := k.gateNSigma > 0 && math.Abs(y) > k.gateNSigma*std
	if gated {
		R *= k.outlierInflation
		S = k.P[0][0] + R
		S = clampMinPosFinite(S, 1e-12)
		std = math.Sqrt(S)
	}

	// Kalman gain:
	// K = P*H^T / S = [P00, P10]^T / S
	K0 := k.P[0][0] / S
	K1 := k.P[1][0] / S

	// State update: x = x + K*y
	k.x[0] += K0 * y
	k.x[1] += K1 * y

	// Covariance update (Joseph form) for numerical stability:
	//
	// P = (I-KH) * P * (I-KH)^T + K*R*K^T
	//
	// With H = [1, 0], K = [K0, K1]^T,
	// A = (I - K*H) = [[1-K0, 0],
	//                 [-K1,  1]]
	P00 := k.P[0][0]
	P01 := k.P[0][1]
	P10 := k.P[1][0]
	P11 := k.P[1][1]

	A00 := 1 - K0
	A01 := 0.0
	A10 := -K1
	A11 := 1.0

	// AP = A*P
	AP00 := A00*P00 + A01*P10
	AP01 := A00*P01 + A01*P11
	AP10 := A10*P00 + A11*P10
	AP11 := A10*P01 + A11*P11

	// APA = (A*P)*A^T
	newP00 := AP00*A00 + AP01*A01
	newP01 := AP00*A10 + AP01*A11
	newP10 := AP10*A00 + AP11*A01
	newP11 := AP10*A10 + AP11*A11

	// + K R K^T
	newP00 += K0 * R * K0
	newP01 += K0 * R * K1
	newP10 += K1 * R * K0
	newP11 += K1 * R * K1

	// Enforce symmetry (defensive against floating point drift).
	s01 := 0.5 * (newP01 + newP10)
	k.P[0][0] = clampNonNegFinite(newP00)
	k.P[0][1] = s01
	k.P[1][0] = s01
	k.P[1][1] = clampNonNegFinite(newP11)

	return k.x[0]
}

func clampNonNegFinite(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return 0
	}
	return v
}

func clampMinPosFinite(v, min float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return min
	}
	if v < min {
		return min
	}
	return v
}
