"""Multi-agent orchestrator: agent registry, validated task DAG, parallel layered execution."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any


@dataclass
class Task:
    id: str
    agent: str
    description: str = ""
    depends_on: tuple[str, ...] = ()


@dataclass
class TaskResult:
    task_id: str
    status: str  # "ok" or "failed"
    output: Any = None
    error: str | None = None


class Orchestrator:
    def __init__(self, max_workers=4):
        self.agents = {}
        self.max_workers = max_workers

    def register(self, name, fn):
        if name in self.agents:
            raise ValueError(f"agent already registered: {name}")
        self.agents[name] = fn
        return fn

    def plan(self, tasks):
        by_id = {}
        for task in tasks:
            if task.id in by_id:
                raise ValueError(f"duplicate task id: {task.id}")
            if task.agent not in self.agents:
                raise ValueError(f"unknown agent: {task.agent}")
            by_id[task.id] = task
        for task in tasks:
            for dep in task.depends_on:
                if dep not in by_id:
                    raise ValueError(f"task {task.id} depends on unknown task: {dep}")

        remaining = {t.id: set(t.depends_on) for t in tasks}
        layers = []
        while remaining:
            ready = [tid for tid, deps in remaining.items() if not deps]
            if not ready:
                raise ValueError("cycle detected in task dependencies")
            layers.append([by_id[tid] for tid in ready])
            for tid in ready:
                del remaining[tid]
            for deps in remaining.values():
                deps.difference_update(ready)
        return layers

    @staticmethod
    def _call(fn, task, context):
        try:
            return TaskResult(task.id, "ok", output=fn(task.description, context))
        except Exception as exc:
            return TaskResult(task.id, "failed", error=f"{type(exc).__name__}: {exc}")

    def run(self, tasks):
        layers = self.plan(list(tasks))
        results = {}
        for layer in layers:
            runnable = []
            for task in layer:
                failed_dep = next(
                    (d for d in task.depends_on if results[d].status != "ok"), None
                )
                if failed_dep is not None:
                    results[task.id] = TaskResult(
                        task.id, "failed", error=f"dependency failed: {failed_dep}"
                    )
                else:
                    context = {d: results[d].output for d in task.depends_on}
                    runnable.append((task, context))
            if not runnable:
                continue
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(runnable))) as pool:
                futures = [
                    (task, pool.submit(self._call, self.agents[task.agent], task, context))
                    for task, context in runnable
                ]
                for task, future in futures:
                    results[task.id] = future.result()
        return results
