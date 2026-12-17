import unittest

from voice_agent import ASR, LLM, TTS, AgentState, VoiceAgent


class FakeASR(ASR):
    def __init__(self, calls):
        self.calls = calls

    def transcribe(self, audio):
        self.calls.append(("asr", audio))
        return "hello"


class FakeLLM(LLM):
    def __init__(self, calls):
        self.calls = calls

    def respond(self, history, user_text):
        self.calls.append(("llm", len(history), user_text))
        return f"echo: {user_text}"


class FakeTTS(TTS):
    def __init__(self, calls):
        self.calls = calls

    def synthesize(self, text):
        self.calls.append(("tts", text))
        return [0.0, 0.1]


class TestVoiceAgent(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.agent = VoiceAgent(FakeASR(self.calls), FakeLLM(self.calls), FakeTTS(self.calls))

    def test_full_turn_calls_components_in_order(self):
        result = self.agent.process_audio([0.2, 0.3])
        self.assertEqual([c[0] for c in self.calls], ["asr", "llm", "tts"])
        self.assertEqual(result.transcript, "hello")
        self.assertEqual(result.response, "echo: hello")
        self.assertEqual(result.audio, [0.0, 0.1])
        self.assertIs(self.agent.state, AgentState.SPEAKING)
        self.assertTrue(self.agent.finish_speaking())
        self.assertIs(self.agent.state, AgentState.IDLE)

    def test_barge_in_mid_speak_resets_to_listening(self):
        self.agent.process_audio([0.2])
        self.assertIs(self.agent.state, AgentState.SPEAKING)
        self.assertTrue(self.agent.barge_in())
        self.assertIs(self.agent.state, AgentState.LISTENING)
        self.assertFalse(self.agent.barge_in())
        result = self.agent.process_audio([0.4])
        self.assertIsNotNone(result)
        self.assertIs(self.agent.state, AgentState.SPEAKING)

    def test_empty_audio_is_noop(self):
        self.assertIsNone(self.agent.process_audio([]))
        self.assertIsNone(self.agent.process_audio(None))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.agent.history, [])
        self.assertIs(self.agent.state, AgentState.IDLE)

    def test_history_grows_across_turns(self):
        self.agent.process_audio([0.1])
        self.assertEqual(
            self.agent.history,
            [{"role": "user", "text": "hello"}, {"role": "assistant", "text": "echo: hello"}],
        )
        self.agent.finish_speaking()
        self.agent.process_audio([0.2])
        self.assertEqual(len(self.agent.history), 4)
        llm_calls = [c for c in self.calls if c[0] == "llm"]
        self.assertEqual([c[1] for c in llm_calls], [0, 2])


if __name__ == "__main__":
    unittest.main()
