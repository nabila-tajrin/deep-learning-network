"""Knowledge graph for jobs, skills, and upskilling programs.

Uses seed_data.json in-memory by default.
Optionally syncs the same structure into Neo4j when credentials are set.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set


@dataclass
class GraphStore:
    skills: Set[str] = field(default_factory=set)
    job_requires: Dict[str, Set[str]] = field(default_factory=dict)
    program_offers: Dict[str, Set[str]] = field(default_factory=dict)
    program_provider: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: Path) -> "GraphStore":
        raw = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        store.skills = set(raw.get("skills", []))
        for job in raw.get("jobs", []):
            store.job_requires[job["name"]] = set(job.get("requires", []))
            store.skills |= store.job_requires[job["name"]]
        for prog in raw.get("programs", []):
            name = prog["name"]
            store.program_offers[name] = set(prog.get("offers", []))
            store.program_provider[name] = prog.get("provider", "")
            store.skills |= store.program_offers[name]
        return store

    def list_jobs(self) -> List[str]:
        return sorted(self.job_requires.keys())

    def required_skills(self, job: str) -> Set[str]:
        key = self._match_job(job)
        if key is None:
            return set()
        return set(self.job_requires[key])

    def skill_gaps(self, job: str, user_skills: Set[str]) -> Set[str]:
        required = self.required_skills(job)
        normalized = {s.strip() for s in user_skills if s.strip()}
        # case-insensitive match
        have = {s.lower() for s in normalized}
        return {r for r in required if r.lower() not in have}

    def programs_for_skills(self, skills: Set[str]) -> List[Dict[str, str]]:
        want = {s.lower() for s in skills}
        hits = []
        for name, offers in self.program_offers.items():
            overlap = {o for o in offers if o.lower() in want}
            if overlap:
                hits.append(
                    {
                        "name": name,
                        "provider": self.program_provider.get(name, ""),
                        "covers": ", ".join(sorted(overlap)),
                    }
                )
        return hits

    def retrieval_context(self, job: str, user_skills: Set[str]) -> str:
        key = self._match_job(job) or job
        required = sorted(self.required_skills(job))
        gaps = sorted(self.skill_gaps(job, user_skills))
        programs = self.programs_for_skills(set(gaps) if gaps else set(required))
        lines = [
            f"Target role: {key}",
            f"Required skills: {', '.join(required) if required else 'unknown role'}",
            f"User skills: {', '.join(sorted(user_skills)) or 'none provided'}",
            f"Skill gaps: {', '.join(gaps) if gaps else 'none — profile covers listed requirements'}",
            "Recommended upskilling programs:",
        ]
        if programs:
            for p in programs:
                lines.append(
                    f"- {p['name']} ({p['provider']}) — covers: {p['covers']}"
                )
        else:
            lines.append("- No mapped programs in the demo seed graph.")
        return "\n".join(lines)

    def _match_job(self, job: str) -> Optional[str]:
        j = job.strip().lower()
        for name in self.job_requires:
            if name.lower() == j or j in name.lower() or name.lower() in j:
                return name
        return None

    def push_to_neo4j(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ) -> bool:
        """Optional: write seed graph into Neo4j (Job/Skill/UpskillingProgram)."""
        uri = uri or os.getenv("NEO4J_URI")
        user = user or os.getenv("NEO4J_USER", "neo4j")
        password = password or os.getenv("NEO4J_PASSWORD")
        if not uri or not password:
            return False
        try:
            from neo4j import GraphDatabase
        except ImportError:
            print("neo4j package not installed; skipping Neo4j load.")
            return False

        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            for skill in self.skills:
                session.run("MERGE (s:Skill {name: $name})", name=skill)
            for job, reqs in self.job_requires.items():
                session.run("MERGE (j:Job {name: $name})", name=job)
                for skill in reqs:
                    session.run(
                        """
                        MATCH (j:Job {name: $job}), (s:Skill {name: $skill})
                        MERGE (j)-[:REQUIRES]->(s)
                        """,
                        job=job,
                        skill=skill,
                    )
            for prog, offers in self.program_offers.items():
                provider = self.program_provider.get(prog, "")
                session.run(
                    "MERGE (p:UpskillingProgram {name: $name, provider: $provider})",
                    name=prog,
                    provider=provider,
                )
                for skill in offers:
                    session.run(
                        """
                        MATCH (p:UpskillingProgram {name: $prog}), (s:Skill {name: $skill})
                        MERGE (p)-[:OFFERS]->(s)
                        """,
                        prog=prog,
                        skill=skill,
                    )
        driver.close()
        print("Seed graph written to Neo4j.")
        return True


def load_default_store() -> GraphStore:
    path = Path(__file__).resolve().parent / "seed_data.json"
    return GraphStore.from_json(path)
