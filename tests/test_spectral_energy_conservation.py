"""Independent sample-domain checks for one-sided spectral telemetry."""
import unittest
import numpy as np
from kinesis.diagnostics.spectral_analysis import ActuatorSpectralAnalyzer

class SpectralEnergyConservation(unittest.TestCase):
    def test_record_length_does_not_change_average_power(self):
        for n in (20,40,80,81):
            x=np.cos(2*np.pi*np.arange(n)/n)
            result=ActuatorSpectralAnalyzer().analyze(x)
            self.assertAlmostEqual(result.total_power,float(np.var(x)),places=12)
    def test_nyquist_and_interior_contributions(self):
        n=32
        k=np.arange(n)
        x=np.sqrt(2)*np.cos(2*np.pi*k/n)+(-1.)**k
        result=ActuatorSpectralAnalyzer(sampling_rate_hz=32,high_freq_cutoff_hz=12,chatter_ratio_threshold=.6).analyze(x)
        self.assertAlmostEqual(result.high_frequency_chatter_ratio,.5,places=12)
        self.assertFalse(result.is_excessive_chatter)
        self.assertAlmostEqual(result.total_power,2.,places=12)
