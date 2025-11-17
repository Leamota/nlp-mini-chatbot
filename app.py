import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load the DialoGPT model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

# Limit for how many tokens of history to keep
MAX_HISTORY_TOKENS = 800  # adjust as needed

def chatbot_response(user_input, history_ids=None):
    # Encode new user input
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')

    # Append input to chat history (if any)
    bot_input_ids = torch.cat([history_ids, new_input_ids], dim=-1) if history_ids is not None else new_input_ids

    #  Trim history if too long
    if bot_input_ids.shape[-1] > MAX_HISTORY_TOKENS:
        bot_input_ids = bot_input_ids[:, -MAX_HISTORY_TOKENS:]

    # Generate response
    output_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode the bot's reply
    reply = tokenizer.decode(output_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)

    # Return reply and updated history
    return reply, output_ids


# Build the Gradio interface
with gr.Blocks(
    css="""
    .chatbot {
        background-color: #f0f0f0;   /* light gray background */
        border-radius: 10px;         /* rounded corners */
        padding: 10px;               /* spacing inside */
    }
    """
) as demo:
    gr.Markdown("# 🤖 Mini Chatbot\nType something below and chat with DialoGPT!")

    #  Apply custom CSS class to chatbot
    chatbot = gr.Chatbot(elem_classes="chatbot")
    msg = gr.Textbox(label="Your message:")
    state = gr.State(None)  # initialize with None

    def respond(user_message, chat_history, history_ids):
        bot_reply, new_history = chatbot_response(user_message, history_ids)
        chat_history = chat_history + [(user_message, bot_reply)]
        return chat_history, new_history

    msg.submit(respond, [msg, chatbot, state], [chatbot, state])


# Run the app
if __name__ == "__main__":
    demo.launch()

