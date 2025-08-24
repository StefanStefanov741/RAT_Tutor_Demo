import sys
import os
from RAG.BOT.pydantic_bot import PydanticAIBot
from RAG.BOT.context_prep_bot import prep_context
from RAG.BOT.removeRepeatingContext import remove_repeating_context

# Change current dir to Database folder to access functions there
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Database')))
from queryDB import query_database

def make_plan(task = "", max_docs = 3, temp=0.7, return_bot_context=False):
    bot = PydanticAIBot(model="gpt-4o-mini", temperature=temp)

    initial_context = query_database(query_text=task, k=max_docs)
    
    # Convert initial_context to string if it's a list of dictionaries
    if isinstance(initial_context, list) and initial_context and isinstance(initial_context[0], dict):
        initial_context_str = "\n".join([
            f"Filename: {item.get('filename', 'Unknown')}, "
            f"Trust Score: {item.get('trust_score', 0)}, "
            f"Text: {item.get('text', '')}"
            for item in initial_context
        ])
    else:
        initial_context_str = str(initial_context)
    
    task = "Task: " + task

    template_context = """You are part of an AI plan maker for achieving a specified task. You are given the task and some initial context information that could be useful for completing the task or creating a plan for it. Extract the useful keywords and phrases from the context and task in order to further query a database and get even more useful information, that will be fed into the next part of the system responsible for making the actual plan. Don't add any explanations or extra words, simply provide the query for the database so that your answer can be used without further preprocessing."

    Context:
    =========
    {context}
    =========
    """

    combined_context = template_context.format(context=initial_context_str)
    combined_context = remove_repeating_context(combined_context)
    bot_response = str(bot.ask(question=task, context=combined_context))

    # Actual answer with final db query
    post_keywords_query = query_database(query_text=bot_response, k=max_docs+2)
    
    # Convert post_keywords_query to string if it's a list of dictionaries
    if isinstance(post_keywords_query, list) and post_keywords_query and isinstance(post_keywords_query[0], dict):
        post_keywords_query_str = "\n".join([
            f"Filename: {item.get('filename', 'Unknown')}, "
            f"Trust Score: {item.get('trust_score', 0)}, "
            f"Text: {item.get('text', '')}"
            for item in post_keywords_query
        ])
    else:
        post_keywords_query_str = str(post_keywords_query)

    template_context2 = """You are a plan builder. You are given a task that needs to be completed and some information context about the problem at hand, extracted by querying a vector database for text that is similar to the task. Use all provided information to build a step by step plan for an autonomous agent to follow in order to complete the task. Provide small enough and actionable steps. Don't add any explanations or extra words, simply provide the plan steps so that your answer can be used without further preprocessing."

    Information Context:
    =========
    {context}
    =========
    """

    combined_context2 = template_context2.format(context=post_keywords_query_str)
    combined_context2 = remove_repeating_context(combined_context2)
    final_bot_response = str(bot.ask(question=task, context=combined_context2))

    if return_bot_context:
        return {
            "plan": final_bot_response,
            "context": post_keywords_query
        }
    else:
        return final_bot_response
