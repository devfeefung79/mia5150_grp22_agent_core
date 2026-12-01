from pydantic import BaseModel, Field


class RunConfig(BaseModel):
	provider: str
	model: str
	git_commit: str | None = None
	git_dirty: bool | None = None
	max_steps: int | None = None
	tools: list[str] | None = None
	max_tokens: int | None = Field(default=None, gt=0)
	top_k: int | None = Field(default=None, gt=0)
	top_p: float | None = Field(default=None, gt=0, le=1)
	temperature: float | None = Field(default=None, ge=0, le=2)
	thinking_level: str | None = None
