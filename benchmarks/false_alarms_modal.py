"""Run ``false_alarms.py`` on Modal, where the full grid takes minutes instead of hours.

    pip install modal && modal setup
    modal run -q benchmarks/false_alarms_modal.py --samples 4000 > false_alarms.json

4,000 samples per combination take about 10 core hours. The computer that starts the run has to stay
connected. ``CONTAINERS`` limits how many machines run at once.
"""

import json

import modal

CONTAINERS = 40

app = modal.App("overfit-audit-false-alarms")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("overfit-audit==0.7.0")
    .env({"OPENBLAS_NUM_THREADS": "1"})
    .add_local_python_source("false_alarms")
)


@app.function(
    image=image,
    cpu=1.0,
    memory=512,
    timeout=600,
    max_containers=CONTAINERS,
    scaledown_window=2,
    restrict_modal_access=True,
)
def run(job):
    import false_alarms

    cell, hits = false_alarms._job(job)
    return cell, {name: int(number) for name, number in hits.items()}


@app.function(image=image, timeout=600, restrict_modal_access=True)
def plan(samples: int):
    import false_alarms

    return false_alarms.jobs(samples, 50)


@app.function(image=image, timeout=600, restrict_modal_access=True)
def total(results) -> str:
    import false_alarms

    return json.dumps(false_alarms.collect(results), indent=1)


@app.local_entrypoint()
def main(samples: int = 200) -> None:
    results = list(run.map(plan.remote(samples), order_outputs=False))
    print(total.remote(results))
