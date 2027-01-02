"""Configuration models for all data sources.

This module defines lightweight Pydantic configuration classes for data sources
without importing heavy ingestion or embedding libraries.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class BaseSourceConfig(BaseModel):
    """Base configuration class for all data sources."""

    id: str = Field(..., description="Source ID")
    enabled: bool = Field(default=True, description="Whether this source is enabled")


class SlackConfig(BaseSourceConfig):
    """Configuration for Slack source."""

    channel_window_minutes: int = Field(default=60, description="Window size in minutes for channel chunking")
    workspace_domain: str = Field(..., description="Workspace domain for constructing URLs")
    user_cache_path: Optional[str] = Field(default=None, description="Path to the user cache file")
    user_cache_ttl_seconds: int = Field(default=7 * 24 * 60 * 60, description="TTL for user cache in seconds")
    tier2_rpm: float = Field(default=18.0, description="Target RPM for Tier 2 methods")
    tier2_cap: float = Field(default=24.0, description="Max RPM for Tier 2 methods")
    tier3_rpm: float = Field(default=45.0, description="Target RPM for Tier 3 methods")
    tier3_cap: float = Field(default=60.0, description="Max RPM for Tier 3 methods")
    initial_lookback_days: int = Field(default=7, description="Initial lookback days for checkpoint")
    channel_types: List[str] = Field(
        default_factory=lambda: ["public_channel", "private_channel", "im", "mpim"],
        description="List of channel types to fetch",
    )
    chunk_time_interval_minutes: int = Field(default=240, description="Max minutes between messages in a chunk")
    chunk_max_size_chars: int = Field(default=2000, description="Max characters per chunk")
    chunk_max_messages: int = Field(default=20, description="Max messages per chunk")
    chunk_similarity_threshold: float = Field(default=0.15, description="Cosine similarity threshold for splitting")
    chunk_embedding_model: str = Field(..., description="Model for semantic embeddings")
    api_retries: int = Field(default=3, description="Number of retries for unexpected API errors")


class JiraConfig(BaseSourceConfig):
    """Configuration for JIRA source."""

    url: str = Field(..., description="JIRA instance URL")
    jql_query: str = Field(
        default="project = '{project}' AND updated >= '{updated_since}' order by updated ASC",
        description="JQL query template. Use {project} and {updated_since} as placeholders.",
    )
    initial_lookback_days: int = Field(default=30, description="Initial lookback days for first run")
    include_comments: bool = Field(default=True, description="Whether to fetch and chunk comments")
    use_cached_data: bool = Field(default=False, description="Whether to persist/use cached data")
    projects: List[str] = Field(..., description="List of JIRA project keys to fetch")
    taggeable_fields: List[str] = Field(
        default_factory=list, description="List of issue fields to include as system tags"
    )

    history_chunk_size: int = Field(default=20, description="Max changelog items per history chunk")

    # Comment chunking configuration
    chunk_max_size_chars: int = Field(default=2000, description="Max characters per comment chunk")
    chunk_max_comments: int = Field(default=10, description="Max comments per comment chunk")
    chunk_similarity_threshold: float = Field(
        default=0.15, description="Cosine similarity threshold for comment chunk splitting"
    )
    chunk_embedding_model: str = Field(..., description="Model for semantic embeddings")


class ConfluenceConfig(BaseSourceConfig):
    """Configuration for Confluence source."""

    url: str = Field(..., description="Confluence instance URL")
    spaces: List[str] = Field(..., description="List of Confluence space keys to fetch")
    use_cached_data: bool = Field(default=False, description="Whether to persist/use cached data")
    initial_lookback_days: Optional[int] = Field(
        default=None, description="Initial lookback days for first run. If None, fetch all."
    )
    chunk_max_size_chars: int = Field(default=1000, description="Max characters per chunk")
