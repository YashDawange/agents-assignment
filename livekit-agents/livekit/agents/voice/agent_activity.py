import logging
from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli
from livekit.plugins import openai

logger = logging.getLogger("realtime-turn-detector")
logger.setLevel(logging.INFO)

load_dotenv()

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        allow_interruptions=True,
        turn_detection="vad",
        stt=openai.STT(model="gpt-4o-mini-transcribe"),
        llm=openai.realtime.RealtimeModel(
            voice="alloy",
        ),
    )

    await session.start(
        agent=Agent(instructions="You are a helpful assistant."),
        room=ctx.room,
    )


if __name__ == "__main__":
    cli.run_app(server)
