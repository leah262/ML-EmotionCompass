"""Security regression tests for bounded sessions and strict media parsing."""

import base64
import time
import unittest

from inference_service import SessionStore
from perception import decode_audio_wav, decode_frame


class SecurityBoundaryTests(unittest.TestCase):
    def test_session_store_enforces_capacity_and_ttl(self) -> None:
        store = SessionStore(max_sessions=2, ttl_seconds=0.01)
        first = store.get("first")
        store.get("second")
        store.get("third")
        self.assertIsNot(store.get("first"), first)

        expiring = store.get("expiring")
        time.sleep(0.02)
        self.assertIsNot(store.get("expiring"), expiring)

    def test_media_decoders_reject_non_data_urls(self) -> None:
        payload = base64.b64encode(b"not-media").decode("ascii")
        with self.assertRaisesRegex(ValueError, "data URL"):
            decode_frame(payload)
        with self.assertRaisesRegex(ValueError, "data URL"):
            decode_audio_wav(payload)

    def test_audio_decoder_rejects_arbitrary_codec_bytes(self) -> None:
        payload = base64.b64encode(b"not-a-wave").decode("ascii")
        with self.assertRaisesRegex(ValueError, "WAV"):
            decode_audio_wav(f"data:audio/wav;base64,{payload}")


if __name__ == "__main__":
    unittest.main()
