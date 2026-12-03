# Standalone Windows executable

1. Open [GitHub Actions](https://github.com/lasquires/all-in-one-transcriber/actions/workflows/build.yml).
2. Select a successful build-binaries run for the desired branch, and download Transcriber-Windows-CUDA for a compatible NVIDIA GPU or Transcriber-Windows-CPU for x64 Windows.
3. Extract the downloaded ZIP and double-click Transcriber.exe.

No separately installed Python, Conda, FFmpeg, CUDA Toolkit or administrator privileges should be required. The CUDA build requires a compatible NVIDIA driver. The executable unpacks the bundled runtime into your Windows user cache on first launch and reuses it afterward. Keep the console open while using the browser interface; close it to stop the app.

Whisper model weights download on first use and are cached for offline transcription. Optional Pyannote diarization still requires Hugging Face model access and a read token for the initial download. Audio is processed locally, and the app listens on loopback only.

The CUDA version is substantially larger than the CPU version. Both are distributed as GitHub Actions artifacts. The Windows smoke test verifies extraction, imports, FFmpeg and the local web interface; NVIDIA inference needs testing on a real GPU. The executable is unsigned and may trigger SmartScreen.

Runtime cache: %LOCALAPPDATA%\AllInOneTranscriber\runtime. Delete it when no instance is running to remove old extracted versions. Model weights are stored separately in the Hugging Face cache.

For a source build, see the steps in .github/workflows/build.yml.
