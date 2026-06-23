from pydantic import BaseModel


class QueryQASchema(BaseModel):
    external_str:str # 用户聊天内容
    messages_top15: list[str] # 历史聊天内容