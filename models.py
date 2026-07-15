from enum import Enum
from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field

class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"

class AgentPhase(str, Enum):
    SETUP = "setup"
    PARSING = "parsing"
    SCORING = "scoring"
    AVAILABILITY = "availability"
    AWAITING_APPROVAL = "awaiting_approval"
    SCHEDULING = "scheduling"
    REPORTING = "reporting"
    COMPLETE = "complete"

class TrajectoryEventType(str, Enum):
    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    DECISION = "decision"
    INJECTION_BLOCKED = "injection_blocked"

class TrajectoryEvent(BaseModel):
    event_id: str
    event_type: TrajectoryEventType
    node: str
    thought: Optional[str] = None
    action: Optional[str] = None
    observation: Optional[Any] = None
    decision: Optional[str] = None
    timestamp: datetime
    iteration: int

class AuditLogEntry(BaseModel):
    entry_id: str
    phase: str
    action: str
    actor: str
    details: dict[str, Any]

class CandidateProfile(BaseModel):
    name: str = Field(description="Full name of the candidate")
    skills: list[str] = Field(description="List of technical skills extracted")
    years: float = Field(description="Number of years of experience")
    education: str = Field(description="Highest degree or academic details")
    projects: list[str] = Field(description="Key software or ML projects listed")

class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(ge=0, le=5, description="Score from 0 to 5")
    evidence: str = Field(description="Direct sentence or exact line match providing evidence")

class ScoreCard(BaseModel):
    candidate_id: str
    name: str
    scores: list[CriterionScore]
    total_weighted_score: float

class RankedCandidate(BaseModel):
    rank: int
    profile: CandidateProfile
    score: ScoreCard
    availability: Optional[list[str]] = None
    schedule: Optional[str] = None
    suggested_slot: Optional[str] = None