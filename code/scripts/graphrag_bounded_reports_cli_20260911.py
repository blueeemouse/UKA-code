"""Official GraphRAG CLI with bounded report JSON fields for failed indexes only."""
from pydantic import BaseModel, Field
from graphrag.index.operations.summarize_communities import community_reports_extractor as reports

class FindingModel(BaseModel):
    summary: str = Field(max_length=160)
    explanation: str = Field(max_length=500)

class CommunityReportResponse(BaseModel):
    title: str = Field(max_length=160)
    summary: str = Field(max_length=600)
    findings: list[FindingModel] = Field(min_length=1, max_length=3)
    rating: float
    rating_explanation: str = Field(max_length=300)

reports.CommunityReportResponse = CommunityReportResponse
from graphrag.cli.main import app
if __name__ == '__main__':
    app()
