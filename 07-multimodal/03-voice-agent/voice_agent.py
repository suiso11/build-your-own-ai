"""Voice agent state machine with injectable ASR, LLM and TTS components."""
from dataclasses import dataclass
from enum import Enum


class AgentState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class ASR:
    def transcribe(self, audio):
        raise NotImplementedError


class LLM:
    def respond(self, history, user_text):
        raise NotImplementedError


class TTS:
    def synthesize(self, text):
        raise NotImplementedError


@dataclass
class TurnResult:
    transcript: str
    response: str
    audio: object


class VoiceAgent:
    """State machine: idle -> listening -> thinking -> speaking.

    A completed turn ends in SPEAKING; call finish_speaking() to return to IDLE
    or barge_in() to interrupt and return to LISTENING.
    """

    def __init__(self, asr, llm, tts):
        if not isinstance(asr, ASR) or not isinstance(llm, LLM) or not isinstance(tts, TTS):
            raise TypeError("asr, llm and tts must implement the ASR/LLM/TTS interfaces")
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.state = AgentState.IDLE
        self.history = []
        self.last_result = None

    def process_audio(self, audio):
        """Run one turn. Empty audio is a no-op returning None."""
        if self.state is AgentState.SPEAKING:
            self.barge_in()  # new audio while speaking interrupts playback
        if not audio:
            return None

        self.state = AgentState.LISTENING
        transcript = self.asr.transcribe(audio)

        self.state = AgentState.THINKING
        response = self.llm.respond(list(self.history), transcript)

        self.history.append({"role": "user", "text": transcript})
        self.history.append({"role": "assistant", "text": response})

        self.state = AgentState.SPEAKING
        speech = self.tts.synthesize(response)

        self.last_result = TurnResult(transcript, response, speech)
        return self.last_result

    def finish_speaking(self):
        """Finish playback and return to idle. Returns False if not speaking."""
        if self.state is not AgentState.SPEAKING:
            return False
        self.state = AgentState.IDLE
        return True

    def barge_in(self):
        """Interrupt speaking and reset to listening. Returns True if interrupted."""
        if self.state is not AgentState.SPEAKING:
            return False
        self.state = AgentState.LISTENING
        return True
