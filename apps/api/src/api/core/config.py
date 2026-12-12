from pydantic_settings import BaseSettings, SettingsConfigDict

"""
This is to make sure that our environment variables are properly configured. For example, This would require 
    OPENAI_API_KEY
    GROQ_API_KEY
    GEMINI_API_KEY
    AWS_ACCESS_KEY_ID
    AWS_SECRET_ACCESS_KEY
    AWS_REGION

to exist in a .env file in the root directory of the project. If those variables wouldn't exist, This would error out
when trying to instantiate this class.

"""
class Config(BaseSettings):
    OPENAI_API_KEY: str
    GROQ_API_KEY: str
    GEMINI_API_KEY: str
    AWS_ACCESS_KEY_ID: str
    AWS_SECRET_ACCESS_KEY: str
    AWS_REGION: str
    LANGSMITH_API_KEY_EVAL_DATASET: str

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


config = Config()