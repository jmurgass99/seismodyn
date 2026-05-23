import json
import os
from typing import Dict

class EngineerProfile:
    def __init__(self, name: str = "default"):
        self.name = name
        self.preferred_drift_limit = 0.008 # JM standard (0.8% instead of 1.0%)
        self.conservatism_factor = 1.1 # 10% safety buffer
        self.min_mass_participation = 95.0 # More strict than 90%
        self.silenced_warnings = []

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
            profile = cls(data['name'])
            profile.__dict__.update(data)
            return profile

class EngineerSoloEngine:
    def __init__(self, system, results, profile: EngineerProfile = None):
        self.system = system
        self.results = results
        self.profile = profile or EngineerProfile()

    def inner_voice(self):
        """
        Ultra-condensed intuitive diagnosis.
        """
        modal = self.system.compute_modal_properties()
        summary = self.results.get_max_summary()
        t1 = modal["periods"][0]
        drift = summary["max_drift"]
        
        print("\n[VOZ INTERIOR]")
        # Intuition 1: Flexibility vs Mass
        if t1 > 1.5:
            print("• El edificio es más flexible de lo que parece.")
        
        # Intuition 2: Drift vs Limit
        if drift > self.profile.preferred_drift_limit:
            print(f"• La deriva ({drift*100:.2f}%) está fuera de TU zona de confort ({self.profile.preferred_drift_limit*100}%).")
        
        # Intuition 3: Distribution
        crit_story = summary["critical_story_drift"]
        if crit_story > 1:
            print(f"• La rigidez está mal distribuida. El problema está en el nivel {crit_story}.")
        
        print("• El sismo tiene energía en periodos que te afectan.")
        print("-" * 15 + "\n")

    def quick_check(self):
        summary = self.results.get_max_summary()
        status = "✅" if summary["max_drift"] < self.profile.preferred_drift_limit else "⚠"
        print(f"{status} QuickCheck: Drift={summary['max_drift']*100:.2f}% | T1={self.system.compute_modal_properties()['periods'][0]:.2f}s")

    def log_session(self, note: str = ""):
        log_file = "dynamics_session.log"
        with open(log_file, "a") as f:
            f.write(f"\n--- SESSION LOG: {self.profile.name} ---\n")
            f.write(f"T1: {self.system.compute_modal_properties()['periods'][0]:.3f}s\n")
            f.write(f"Max Drift: {self.results.get_max_summary()['max_drift']*100:.3f}%\n")
            if note: f.write(f"Note: {note}\n")
        from .._brand import NAME
        print(f"{NAME}: Sesión guardada en {log_file}")
