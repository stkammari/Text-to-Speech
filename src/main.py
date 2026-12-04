import os
import tempfile
import mediapipe as mp
import soundfile as sf



BaseOptions = mp.tasks.BaseOptions
TextToSpeech = mp.tasks.audio.TextToSpeech
TextToSpeechOptions = mp.tasks.audio.TextToSpeechOptions

options = TextToSpeechOptions(
    base_options=BaseOptions(
        model_asset_path="kokoro_int8_gpu_fp16.litertlm",
        delegate= BaseOptions.Delegate.GPU,
    ),
    default_voice_id = 'af_heart',
    cache_dir = os.path.join(tempfile.gettempdir(), "mediapipe_tts_cache"),
)

with TextToSpeech.create_from_options(options) as tts:
    result = tts.synthesize("""The poem is a form of texting... it's the original text. It's a perfecting of a feeling in language - it's a way of saying more with less, just as texting is.""")


    sf.write(
        "output.wav",
        result.samples,
        result.sample_rate_hz
    )

print("Audio Saved Successfully")