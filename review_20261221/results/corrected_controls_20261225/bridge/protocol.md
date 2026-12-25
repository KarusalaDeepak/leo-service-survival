{
  "status": "EXPLORATORY_CORRECTION_FROZEN_BEFORE_RERUN",
  "job": "bridge",
  "fixed_alarm_delay_seconds": 300,
  "continuous_curve": "linear between (0,1) and sampled knots; constant tail",
  "integration": "exact piecewise integration including conditioning cap and residual-service knots",
  "inference": "original paired seeds and pointwise bootstrap; primary retains simultaneous intervals",
  "scope": "simulation correction, not new independent data or confirmatory protocol",
  "source_sha256": {
    "expected_service_controls.py": "e2ccc9f99843604998816f16a444f029307d8fe0d7e18131c12a2c33fab9a1f0",
    "review_rolling_planner.py": "06f6f7ae265b421aa7c727fd4ecae7bfced215cad91fe330c7d839536c63d923",
    "review_scheduler.py": "0492af2f2ef68364262dcdf85021724a508f56e077890cc650869d26fcb07b9f"
  }
}
