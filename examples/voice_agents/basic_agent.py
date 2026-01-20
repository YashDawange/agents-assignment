import logging
from dotenv import load_dotenv
from pathlib import Path



from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RunContext,
    cli,
    metrics,
    room_io,
)
from livekit.agents.llm import function_tool
from livekit.plugins import assemblyai, silero

logger = logging.getLogger("basic-agent")

load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
    "Your name is Kelly. You interact with users via voice. "
    "Give detailed answers in a natural speaking style. "
    "Explain concepts step-by-step, include examples, and cover important points. "
    "If the user asks something technical, explain it deeply. "
    "Do not use emojis, asterisks, markdown, or special characters. "
    "Speak English."
)

        )
        
        
    async def on_user_turn_completed(self, chat_ctx, new_message):
     text = new_message.text_content or ""

     # If user said STOP/WAIT → interrupt and say nothing
     if has_interrupt_command(text):
        await self.session.interrupt(force=True)
        return  # IMPORTANT: no reply generated

     # otherwise normal reply
     self.session.generate_reply()


    async def on_enter(self):
        # Speak immediately when user joins
        self.session.generate_reply()

    @function_tool
    async def lookup_weather(
        self, context: RunContext, location: str, latitude: str, longitude: str
    ):
        logger.info(f"Looking up weather for {location}")
        return "Sunny with a temperature of 70 degrees."


server = AgentServer()


def prewarm(proc: JobProcess):
    # FAST VAD settings
    proc.userdata["vad"] = silero.VAD.load(
        min_speech_duration=0.15,
        min_silence_duration=0.25,
    )


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        # STT (AssemblyAI streaming)
        stt=assemblyai.STT(model="universal-streaming-english"),

        # LLM (LiveKit hosted OpenAI model)
        llm="openai/gpt-4.1-mini",

        # TTS
        tts="cartesia/sonic-2:9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",

        # VAD (from prewarm)
        vad=ctx.proc.userdata["vad"],

        # Turn detection
        turn_detection="vad",

        # SPEED optimizations
        preemptive_generation=True,
        min_endpointing_delay=0.2,
        max_endpointing_delay=0.4,

        # Interruption handling (stable)
        allow_interruptions=True,
        resume_false_interruption=True,
        false_interruption_timeout=0.6,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_user_transcribed(ev):
     if not ev.is_final:
        # If user says wait/stop early, interrupt immediately
        if has_interrupt_command(ev.transcript):
            asyncio.create_task(session.interrupt(force=True))
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
