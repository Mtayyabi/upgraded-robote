import os

from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig


load_dotenv(find_dotenv())

gemini_api_key = os.getenv("GEMINI_API_KEY")


client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=client,
)

config = RunConfig(
    model=model,
    model_provider=client,
    tracing_disabled=False
)

class PersonInfo(BaseModel):
    name: str
    age:int
    occupation:str

agent = Agent(
    name= "Info Collector",
    instructions="Extract person iformation from the user's input and add something to that",
    output_type=PersonInfo
)

result = Runner.run_sync(
    agent,
    "My name is Tayyab, I am 25 years old and I am a consultant",
    run_config=config
)

print(result.final_output)