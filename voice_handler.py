import requests
import os

def handle_voice_note(media_url, client):
    """
    Downloads audio from Twilio and transcribes it using OpenAI.
    Args:
        media_url (str): The URL of the audio file from Twilio.
        client (OpenAI): The active OpenAI client connection.
    Returns:
        str: The transcribed text.
    """
    try:
        print(f"🎙️ Downloading Voice Note: {media_url}")
        
        # 1. Download the audio file
        response = requests.get(media_url)
        
        if response.status_code == 200:
            filename = "temp_voice_note.ogg" # WhatsApp sends OGG files
            
            # Save the file locally
            with open(filename, 'wb') as f:
                f.write(response.content)
            
            # 2. Transcribe using the passed OpenAI client
            with open(filename, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1", 
                    file=audio_file
                )
            
            # Optional: Cleanup (delete file after use to save space)
            if os.path.exists(filename):
                os.remove(filename)

            return transcript.text
        else:
            print("❌ Failed to download audio from Twilio.")
            return "(I sent a voice message, but the connection failed.)"
            
    except Exception as e:
        print(f"❌ Voice Error: {e}")
        return "(Unintelligible audio)"