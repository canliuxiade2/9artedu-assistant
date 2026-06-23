from typing import TypedDict

from app.repository.archive_messages_repository import ArchiveMessagesRepository
from app.repository.milvus.message_qa_repository import QARepository


class QueryQAContext(TypedDict):
    archive_mysql_repository: ArchiveMessagesRepository
    qa_milvus_repository : QARepository

