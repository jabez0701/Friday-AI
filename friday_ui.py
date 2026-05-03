from threading import Lock, Thread

import gradio as gr
import pyttsx3
import speech_recognition as sr

from brain.chat import SecondBrainSession
from brain.voice import configure_tts_engine


speech_lock = Lock()


def transcribe_audio(audio_path):
    if not audio_path:
        return ""

    recognizer = sr.Recognizer()

    with sr.AudioFile(audio_path) as source:
        audio_data = recognizer.record(source)

    try:
        return recognizer.recognize_google(audio_data)
    except sr.RequestError:
        try:
            return recognizer.recognize_sphinx(audio_data)
        except (sr.RequestError, sr.UnknownValueError) as exc:
            raise gr.Error(
                "Voice recognition is unavailable right now. Try text input for the demo."
            ) from exc
    except sr.UnknownValueError as exc:
        raise gr.Error(
            "I couldn't understand the audio. Please try again or use text input."
        ) from exc


def speak_response(text):
    if not text:
        return

    def runner(message):
        with speech_lock:
            try:
                engine = configure_tts_engine(pyttsx3.init())
                engine.say(message)
                engine.runAndWait()
            except Exception:
                pass

    Thread(target=runner, args=(text,), daemon=True).start()


def get_session(session):
    return session if session is not None else SecondBrainSession()


def submit_message(text_input, audio_input, chat_history, session):
    session = get_session(session)
    chat_history = chat_history or []

    prompt = (text_input or "").strip()
    transcript = ""

    if not prompt and audio_input:
        transcript = transcribe_audio(audio_input).strip()
        prompt = transcript

    if not prompt:
        raise gr.Error("Enter a message or record audio.")

    assistant_message, learning_hint = session.process_user_message(prompt)
    response_text = assistant_message["content"]

    speak_response(response_text)

    display_response = response_text
    if learning_hint:
        display_response = f"{response_text}\n\nLearning state: {learning_hint}"

    chat_history = chat_history + [(prompt, response_text)]

    return chat_history, session, transcript, display_response, "", None


def clear_chat():
    return [], SecondBrainSession(), "", "", "", None


with gr.Blocks(title="Friday UI") as demo:
    gr.Markdown("# Friday")
    gr.Markdown("Use text or microphone input. Responses are displayed and spoken aloud.")

    session_state = gr.State(SecondBrainSession())
    chatbox = gr.Chatbot(label="Conversation", height=420)

    with gr.Row():
        text_input = gr.Textbox(
            label="Text Input",
            placeholder="Type a message for Friday",
            lines=2,
        )
        audio_input = gr.Audio(
            label="Voice Input",
            sources=["microphone"],
            type="filepath",
        )

    transcript_box = gr.Textbox(label="Voice Transcript", interactive=False)
    response_box = gr.Textbox(label="Latest Response", interactive=False, lines=6)

    with gr.Row():
        send_button = gr.Button("Send", variant="primary")
        clear_button = gr.Button("Clear")

    send_button.click(
        fn=submit_message,
        inputs=[text_input, audio_input, chatbox, session_state],
        outputs=[chatbox, session_state, transcript_box, response_box, text_input, audio_input],
    )

    text_input.submit(
        fn=submit_message,
        inputs=[text_input, audio_input, chatbox, session_state],
        outputs=[chatbox, session_state, transcript_box, response_box, text_input, audio_input],
    )

    clear_button.click(
        fn=clear_chat,
        outputs=[chatbox, session_state, transcript_box, response_box, text_input, audio_input],
    )


if __name__ == "__main__":
    demo.launch()
