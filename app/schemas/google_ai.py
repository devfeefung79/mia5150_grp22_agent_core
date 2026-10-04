from pydantic import BaseModel, Field


class GooglePart(BaseModel):
	text: str


class GoogleContent(BaseModel):
	role: str = 'user'
	parts: list[GooglePart] = Field(min_length=1)


class GoogleGenerationConfig(BaseModel):
	temperature: float | None = Field(default=None, ge=0, le=2)
	top_p: float | None = Field(default=None, gt=0, le=1)
	top_k: int | None = Field(default=None, gt=0)
	max_output_tokens: int | None = Field(default=None, gt=0)
	stop_sequences: list[str] | None = None
	response_mime_type: str | None = None


class GoogleRequest(BaseModel):
	contents: list[GoogleContent] = Field(min_length=1)
	system_instruction: GoogleContent | None = None
	generation_config: GoogleGenerationConfig | None = None


class GoogleCandidate(BaseModel):
	content: GoogleContent
	finish_reason: str | None = None
	index: int | None = Field(default=None, ge=0)


class GoogleUsageMetadata(BaseModel):
	prompt_token_count: int | None = Field(default=None, ge=0)
	candidates_token_count: int | None = Field(default=None, ge=0)
	total_token_count: int | None = Field(default=None, ge=0)


class GoogleResponse(BaseModel):
	candidates: list[GoogleCandidate] = Field(default_factory=list)
	usage_metadata: GoogleUsageMetadata | None = None
	model_version: str | None = None
	response_id: str | None = None
