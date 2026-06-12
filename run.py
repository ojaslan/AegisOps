"""
run.py — launch AegisOps dashboard or run the simulation headlessly.

Usage:
    python run.py                 # Launch Streamlit dashboard (default)
    python run.py --headless      # Run simulation + print metrics to terminal
    python run.py --test          # Run unit tests
    python run.py --inject chaos  # Start headless + random chaos injection
"""

import sys
import os
import argparse
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def run_dashboard():
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        os.path.join(ROOT, "dashboard", "app.py"),
        "--server.port=8501",
        "--server.address=0.0.0.0",
    ]
    print("🛡  Starting AegisOps dashboard at http://localhost:8501")
    subprocess.run(cmd)


def run_headless(chaos: bool = False):
    from simulator.infrastructure      import InfrastructureSimulator
    from simulator.fault_injector       import FaultInjector
    from simulator.workload_generator   import WorkloadGenerator, WorkloadConfig, WorkloadPattern
    from collectors.metrics_collector   import MetricsCollector
    from collectors.log_collector       import LogCollector
    from collectors.event_collector     import EventCollector
    from ai_engine.anomaly_detector     import AnomalyDetector
    from ai_engine.failure_predictor    import FailurePredictor
    from ai_engine.health_score         import HealthScoreEngine
    from self_healing.auto_remediation  import AutoRemediation

    print("🛡  AegisOps — Headless Simulation")
    print("─" * 50)

    infra    = InfrastructureSimulator()
    faults   = FaultInjector(infra)
    workload = WorkloadGenerator(infra, WorkloadConfig(pattern=WorkloadPattern.DIURNAL))
    metrics  = MetricsCollector(infra, poll_interval=5.0)
    logs     = LogCollector(infra, poll_interval=3.0)
    events   = EventCollector(infra, metrics, poll_interval=5.0)
    anomaly  = AnomalyDetector()
    pred     = FailurePredictor()
    health   = HealthScoreEngine()
    remediation = AutoRemediation(infra)

    workload.start(5.0)
    metrics.start()
    logs.start()
    events.start()

    if chaos:
        faults.start_chaos(interval_seconds=60)
        print("💥 Chaos mode enabled")

    tick = 0
    try:
        while True:
            tick += 1
            time.sleep(5)
            snapshot = metrics.latest_snapshot()
            scores   = health.update(snapshot)
            infra_h  = health.infra_health()
            new_rows = metrics.all_recent(seconds=10)
            anomalies_found = anomaly.ingest(new_rows)
            preds_found     = pred.ingest(new_rows)

            print(f"\n[Tick {tick:04d}] Infra Health: {infra_h['score']:.0f}/100 "
                  f"({infra_h['trend']}) | RPS: {workload._current_rps:.0f}")

            # Print worst nodes
            worst = health.worst_nodes(3)
            for w in worst:
                print(f"  ⚠  {w['node_id']:12s} score={w['score']:.0f} trend={w['trend']}")

            # Print anomalies
            if anomalies_found:
                print(f"  🔍 {len(anomalies_found)} new anomaly(s)")

            # Print high-risk predictions
            high_risk = pred.high_risk_nodes(threshold=0.5)
            for hr in high_risk:
                print(f"  🔮 {hr['node_id']} failure prob={hr['probability']:.0%} "
                      f"[{hr['risk_level']}]")

            # Print active faults
            active = faults.active_faults()
            if active:
                print(f"  💥 Active faults: {[f['fault_type'] for f in active]}")

    except KeyboardInterrupt:
        print("\n\n🛑 Simulation stopped.")
        workload.stop()
        metrics.stop()
        logs.stop()
        events.stop()
        if chaos:
            faults.stop_chaos()


def run_tests():
    import unittest
    loader = unittest.TestLoader()
    suite  = loader.discover(os.path.join(ROOT, "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


def main():
    parser = argparse.ArgumentParser(description="AegisOps — Autonomous Infrastructure Guardian")
    parser.add_argument("--headless", action="store_true", help="Run headless simulation")
    parser.add_argument("--inject",   choices=["chaos"],    help="Injection mode")
    parser.add_argument("--test",     action="store_true",  help="Run unit tests")
    args = parser.parse_args()

    os.makedirs(os.path.join(ROOT, "data"),    exist_ok=True)
    os.makedirs(os.path.join(ROOT, "models"),  exist_ok=True)
    os.makedirs(os.path.join(ROOT, "reports", "postmortems"),    exist_ok=True)
    os.makedirs(os.path.join(ROOT, "reports", "health_reports"), exist_ok=True)

    if args.test:
        run_tests()
    elif args.headless:
        run_headless(chaos=(args.inject == "chaos"))
    else:
        run_dashboard()


if __name__ == "__main__":
    main()