import gradio as gr
from RAG.BOT.plan_adviser_v2 import get_plan_advice_from_file
from RAG.BOT.project_qa_chatbot import ContextChatBot
from RAG.BOT.pydantic_bot import PydanticAIBot
from RAG.BOT.rules_fetcher import pass_specific_rules
import os

def add_user_message(message, history):
    # Add only the user's message to the chat history
    return history + [[message, None]]

def get_bot_response(history, context):
    # Get the last user message from history
    last_user_message = history[-1][0]
    
    # Create a history without the last incomplete message for context
    chat_history = history[:-1] if len(history) > 1 else []

    # Get response from the chatbot
    chatbot = ContextChatBot(model="gpt-4o-mini", temperature=0.7)
    role_context = "You are a helpful project planning assistant. Help the user understand and improve their project plan based on the feedback provided. Try not to give away answers or work, just push them in the right direction. If the user tries to change the topic completely and outside the project, decline to answer."
    response = chatbot.chat(
        question=last_user_message,
        information_context=context,
        role_context=role_context,
        chat_history=chat_history
    )
    
    # Update the last message with the bot's response
    history[-1][1] = response
    return history

with gr.Blocks() as demo:
    gr.HTML("""<div style="text-align: center; margin-top: 20px;">
        <h3>Project Plan Adviser</h3>
        <p>Use this service, to recieve curated feedback on your project plan.</p>
    </div>""")
    
    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="Upload your Project Plan Proposal PDF", type="binary")
        with gr.Column():
            output = gr.Textbox(label="Plan Adviser Feedback")
    
    feedback_state = gr.State(None)
    plan_text_state = gr.State(None)
    
    with gr.Row():
        chatbot = gr.Chatbot(
            label="Ask questions about your plan", 
            height=400, 
            value=[["", "Feel free to ask specific questions about my feedback or general questions about your project plan."]]
        )
        
    with gr.Row():
        chat_input = gr.Textbox(
            label="Ask a question", 
            placeholder="What do you mean by...",
            interactive=False
        )
    
    # Process file upload directly in the change event
    def process_file_upload(file_bytes):
        if file_bytes is None:
            return "Please upload a PDF file containing your project plan.", None, None, gr.update(interactive=False), []

        result = get_plan_advice_from_file(file_bytes)

        if isinstance(result, dict):
            bot_advice = result.get("advice", "")
            plan_as_text = result.get("plan_text", "")
        else:
            result_list = list(result)
            bot_advice = result_list[0]
            plan_as_text = result_list[1] if len(result_list) > 1 else ""

        # Combine text and feedback
        combined_context = f"Project Plan Text:\n{plan_as_text}\n\nFeedback:\n{bot_advice}"


        # Get the rules
        rules = pass_specific_rules(explicit_rules_file_path="RAG/BOT/Rules/explicit_rules _ALWAYS_KEEP.txt")

        # Use pedantic bot to initiate conversation
        pbot = PydanticAIBot(model="gpt-4o-mini", temperature=0.7)
        init_prompt = (
            f"Carefully examine the student's plan's sections and make sure the structure of the project plan is correct and following the rules: \n{rules}. It is especially important that all of the must have sections are present, even if the name of the section is different (the actual naming is not that important, so long as it does include the section). If you notice a specific section from the listed rules missing completely, just mention that section.\n"
            "If the overall structure of the plan looks good, dont even mention it explicitly, and look at the feedback section provided and the user's draft, greet the user and suggest one point "
            "from the feedback to focus on first. Explain why it’s important and suggest a way to improve it, without giving away any answer or doing the work for them." \
            "But if the structure is not according the guidelines explined in the rules, focus on that when you greet the user."\
            "Also make sure to end on something like: Would you like me to suggest another improvement for your project or clarify anything in my previous point or in general from the generated feedback?"
        )
        init_message = pbot.ask(question=init_prompt, context=combined_context)

        # Format it for the chatbot UI
        initial_chat = [["", init_message]]

        return bot_advice, bot_advice, combined_context, gr.update(interactive=True), initial_chat
    
    # Update feedback, state, and enable chat input
    file_input.change(
        process_file_upload, 
        inputs=[file_input], 
        outputs=[output, feedback_state, plan_text_state, chat_input, chatbot]
    )
    
    # Handle chat interactions
    chat_input.submit(
        add_user_message,
        inputs=[chat_input, chatbot],
        outputs=[chatbot]
    ).then(
        lambda: "",
        None,
        [chat_input]
    ).then(
        get_bot_response,
        inputs=[chatbot, plan_text_state],
        outputs=[chatbot]
    )

if __name__ == "__main__":
    print("Loaded API key:", os.getenv("OPENAI_API_KEY"))
    demo.launch(share=True)
