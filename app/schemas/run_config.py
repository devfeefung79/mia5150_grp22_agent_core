from pydantic import BaseModel


class RunConfig(BaseModel):
	provider: str
	model: str
	git_commit: str | None = None
	git_dirty: bool | None = None
	max_steps: int | None = None
	tools: list[str] | None = None
