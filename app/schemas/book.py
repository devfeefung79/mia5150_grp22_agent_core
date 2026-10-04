from pydantic import BaseModel, Field


class Book(BaseModel):
	title: str = Field(min_length=1, max_length=12000)
	author: str = Field(min_length=1, max_length=12000)
	isbn: str = Field(min_length=10, max_length=13)
