import requests
from RAG.BOT.pydantic_bot import PydanticAIBot
from RAG.BOT.plan_maker import make_plan
from RAG.BOT.rules_fetcher import get_rules_context
from RAG.Database.config import PARSING_SERVICE_IP
import json

def json_to_string(json_data):
    return "\n".join(item["text"] for item in json_data if "text" in item)

def get_plan_advice_from_file(file_obj):
    url = f"http://{PARSING_SERVICE_IP}:5000/process-pdf-fast"
    bot = PydanticAIBot(model="gpt-4o-mini", temperature=0.7)

    files = {'file': file_obj}
    response = requests.post(url, files=files, timeout=450)

    if response.status_code == 200:
        plan_as_text = json_to_string(response.json()).replace("- ","")
        project_title = str(bot.ask(
            question="From the provided context find and return only the title of the project plan. Do not give any other responses or extra words, since your response will be fed into another system and it needs to be just the title.",
            context=plan_as_text[0:1200]
        ))

        task = "Create a project plan for my university research project, called: " + project_title

        bot_plan_and_context = make_plan(
            task = task,
            max_docs = 3,
            temp=0.7,
            return_bot_context=True
        )
        bot_plan = bot_plan_and_context["plan"]
        project_context_list = bot_plan_and_context["context"]
        
        # Format the project context into a readable string
        project_context = ""
        for item in project_context_list:
            project_context += f"Filename: {item.get('filename', 'Unknown')}\n"
            project_context += f"Text: {item.get('text', '')}\n"
            project_context += f"Trust Score: {item.get('trust_score', 0)}\n\n"
        
        rules = get_rules_context(file_folder="RAG/BOT/Rules")

        bot_advice = bot.ask(
            question="Provide pointers, tips and overall advice for improving the university student group project plan proposal. Don't give an intro, showing you are a chatbot, simply provide the feedback. In the context you have the extracted text from the plan proposal as well as in the end you have a summarized steps only plan. You also have rules the team must abide by when creating their project and some context information about the project itself. Look at the whole provided context and focus on the actual plan proposal by the students. Give useful feedback to the students on what they need to improve based on the rest of the context you have.",
            context=plan_as_text+"    Plan Super Short Summary: "+bot_plan+"    Rules for projects: "+rules+"    Project info: "+project_context
        )
        return bot_advice
    else:
        return f"Error: {response.status_code} - {response.json()}"
