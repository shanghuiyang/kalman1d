package main

import (
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/shanghuiyang/kalman1d"
)

// This example simulates:
// - A robot car approaching an obstacle at (approximately) constant velocity
// - Ultrasonic range measurements with Gaussian noise
// - Occasional outliers (spikes / zeros)
//
// It demonstrates N-sigma innovation gating with "soft" outlier handling:
// when a sample is gated as an outlier, the filter inflates measurement noise R
// (via OutlierInflation), reducing the Kalman gain for that update.

const (
	dt        = 0.05 // 50 ms sampling period
	steps     = 80
	trueV     = -20.0 // cm/s (negative means distance is decreasing)
	trueStart = 120.0 // cm
	// Initial covariance (variances): represent your uncertainty about the initial state.
	// - initPosVar unit: cm^2, sqrt(initPosVar) is the initial position std-dev (cm)
	// - initVelVar unit: (cm/s)^2, sqrt(initVelVar) is the initial velocity std-dev (cm/s)
	initPosVar     = 200.0
	initVelVar     = 2000.0
	sigmaZ         = 3.0   // cm, measurement noise std-dev
	sigmaA         = 150.0 // cm/s^2, process noise std-dev (acceleration)
	gateNSigma     = 3.5   // typical values: 3~4
	spikeProb      = 0.06  // spike probability
	zeroProb       = 0.04  // probability of reading zero (e.g. missed echo)
	spikeAmplitude = 180.0 // spike amplitude (cm)
)

func main() {

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	trueX := trueStart

	// Build a config explicitly (do not rely on DefaultConfig).
	cfg := &kalman1d.Config{
		InitX:            trueStart,
		InitV:            trueV,
		InitPosVar:       initPosVar,
		InitVelVar:       initVelVar,
		SigmaA:           sigmaA,
		SigmaZ:           sigmaZ,
		GateNSigma:       gateNSigma,
		OutlierInflation: 100, // when gated, set R = R * OutlierInflation (>= 1)
	}
	kf := kalman1d.NewFilter(cfg)

	fmt.Printf("dt=%.2fs sigmaZ=%.1fcm sigmaA=%.1fcm/s^2 gate=%.1fσ\n", dt, sigmaZ, sigmaA, gateNSigma)
	fmt.Printf("%3s %9s %9s %9s\n",
		"i", "true(cm)", "z(cm)", "xEst")

	for i := 0; i < steps; i++ {
		// Ground truth motion (constant velocity).
		trueX += trueV * dt
		if trueX < 2 {
			trueX = 2
		}

		// Measurement = truth + Gaussian noise + occasional outliers.
		z := trueX + sigmaZ*randNorm(rng)
		u := rng.Float64()
		switch {
		case u < zeroProb:
			z = 0
		case u < zeroProb+spikeProb:
			// Allow both positive/negative spikes while keeping distance non-negative.
			z = math.Max(0, z+(2*rng.Float64()-1)*spikeAmplitude)
		}

		xEst := kf.Update(z, dt)

		fmt.Printf("%3d %9.1f %9.1f %9.1f\n",
			i, trueX, z,
			xEst,
		)
	}
}

// randNorm returns a standard normal sample (mean=0, std=1).
func randNorm(r *rand.Rand) float64 {
	// Box-Muller transform
	u1 := r.Float64()
	if u1 < 1e-12 {
		u1 = 1e-12
	}
	u2 := r.Float64()
	return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
}
