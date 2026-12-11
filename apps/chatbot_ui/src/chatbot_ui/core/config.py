from pydantic_settings import BaseSettings, SettingsConfigDict

class Config(BaseSettings):

# api = service name of the docker compose because both containers are running in the same network
    API_URL: str = "http://api:8000"

    model_config = SettingsConfigDict(env_file=".env")

config = Config()