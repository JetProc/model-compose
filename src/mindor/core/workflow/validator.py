from typing import Dict, List, Set
from mindor.dsl.schema.workflow import WorkflowConfig
from mindor.dsl.schema.component import ComponentConfig
from mindor.dsl.schema.job import (
    JobConfig, ComponentJobConfig, ForEachJobConfig, LoopJobConfig, AccumulateJobConfig, PipelineJobConfig
)
from mindor.core.component import ComponentResolver
from mindor.core.component.base import ActionResolver

class WorkflowValidator:
    def __init__(self, workflow: WorkflowConfig, components: List[ComponentConfig]):
        self.workflow: WorkflowConfig = workflow
        self.component_resolver = ComponentResolver(components)
        self.errors: List[str] = []

    def validate(self) -> List[str]:
        self.errors = []

        if self.workflow.jobs:
            self._validate_duplicate_job_ids()
            for job in self.workflow.jobs:
                self._validate_job_references(job, f"workflow '{self.workflow.id}'.job '{job.id}'")
            self.errors.extend(JobGraphValidator(self.workflow.jobs, self.workflow.id).validate())

        return self.errors

    def _validate_duplicate_job_ids(self) -> None:
        seen: Set[str] = set()

        for job in self.workflow.jobs:
            if job.id == "__job__":
                continue

            if job.id in seen:
                self.errors.append(
                    f"workflow '{self.workflow.id}'.job '{job.id}'.id: "
                    f"Duplicate job ID '{job.id}'"
                )
            else:
                seen.add(job.id)

    def _validate_job_references(self, job: JobConfig, path: str) -> None:
        if isinstance(job, (ForEachJobConfig, LoopJobConfig, AccumulateJobConfig)):
            self._validate_job_references(job.do, f"{path}.do")
        elif isinstance(job, PipelineJobConfig):
            for index, step in enumerate(job.steps):
                self._validate_job_references(step, f"{path}.steps[{index}]")
        elif isinstance(job, ComponentJobConfig):
            self._validate_component_job(job, path)

    def _validate_component_job(self, job: ComponentJobConfig, path: str) -> None:
        component = job.component
        if isinstance(component, str):
            _, component = self.component_resolver.resolve(component, raise_on_error=False)
            if component is None:
                if job.component == "__default__":
                    reason = (
                        "multiple components exist and none has 'default: true'"
                        if self.component_resolver.components else "no components are defined"
                    )
                    self.errors.append(f"{path}.component: Uses default component but {reason}")
                else:
                    self.errors.append(
                        f"{path}.component: References non-existent component '{job.component}'"
                    )
                return

        _, action = ActionResolver(component.actions).resolve(job.action, raise_on_error=False)
        if action is not None:
            return

        if job.action == "__default__":
            reason = (
                "multiple actions and none has 'default: true'"
                if component.actions else "no actions"
            )
            self.errors.append(
                f"{path}.action: Uses default action but component '{component.id}' has {reason}"
            )
        else:
            self.errors.append(
                f"{path}.action: References non-existent action '{job.action}' "
                f"on component '{component.id}'"
            )

class JobGraphValidator:
    def __init__(self, jobs: List[JobConfig], workflow_id: str):
        self.jobs: Dict[str, JobConfig] = { job.id: job for job in jobs }
        self.workflow_id: str = workflow_id
        self.errors: List[str] = []

    def validate(self) -> List[str]:
        self.errors = []

        self._validate_job_references()
        self._validate_entry_job_exists()
        self._validate_no_dependency_cycles()

        return self.errors

    def _validate_job_references(self) -> None:
        for job in self.jobs.values():
            for dependency_id in self._flatten_job_depends_on(job):
                if dependency_id == job.id:
                    self.errors.append(
                        f"workflow '{self.workflow_id}'.job '{job.id}'.depends_on: "
                        f"Job '{job.id}' depends on itself"
                    )
                    continue

                if dependency_id not in self.jobs:
                    self.errors.append(
                        f"workflow '{self.workflow_id}'.job '{job.id}'.depends_on: "
                        f"Job '{job.id}' references non-existent job '{dependency_id}'"
                    )
                    continue

            for target_job_id in job.get_routing_jobs():
                if target_job_id not in self.jobs:
                    self.errors.append(
                        f"workflow '{self.workflow_id}'.job '{job.id}': "
                        f"Routing target '{target_job_id}' does not exist"
                    )

    def _validate_entry_job_exists(self) -> None:
        entry_jobs = [ job for job in self.jobs.values() if not job.depends_on ]

        if not entry_jobs:
            self.errors.append(
                f"workflow '{self.workflow_id}': "
                f"has no entry job (all jobs have depends_on)"
            )

    def _validate_no_dependency_cycles(self) -> None:
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def _detect_cycle(job_id: str):
            if job_id in visiting:
                self.errors.append(
                    f"workflow '{self.workflow_id}': "
                    f"Dependency cycle detected involving job '{job_id}'"
                )
                return

            if job_id in visited or job_id not in self.jobs:
                return

            visiting.add(job_id)

            for dependency_id in self._flatten_job_depends_on(self.jobs[job_id]):
                _detect_cycle(dependency_id)

            visiting.remove(job_id)
            visited.add(job_id)

        for job in self.jobs.values():
            if job.id not in visited:
                _detect_cycle(job.id)

    def _flatten_job_depends_on(self, job: JobConfig) -> List[str]:
        return [ job_id for item in job.depends_on for job_id in (item if isinstance(item, list) else [ item ]) ]
