import asyncio
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from mcp_use import MCPAgent, MCPClient
import os

async def run_memory_chat():
    """ run a chat using MCPAgent's built in conversation memory"""
    #load environment variables
    load_dotenv()
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
    #config file path
    config_file= "browser_mcp.json"
    print("Initializing chat.....")

    #create MCP client and agent with memory enabled
    client=MCPClient.from_config_file(config_file)
    llm=ChatGroq(model="qwen-qwq-32b")

    #create agent with memory enabled=true
    agent=MCPAgent(
        llm=llm,
        client=client,
        max_steps=15,
        memory_enabled=True, # enable built in conversation memory
    )

    print("\n===Interactive MCP Chat===")
    print("Type 'exit' or quit to end the conversation.")
    print("Type 'clear' to clear the conversation memory.")
    print("================================\n")

    try:
        #Main Chat loop
        while True:
            # get user input
            user_input=input("\nYou: ")

            #check for exit commands
            if user_input.lower() in ["exit", "quit"]:
                print("ending conversation.....")
                break

            #check for clear history command
            if user_input.lower() == "clear":
                agent.clear_conversation_history()
                print("Conversation history cleared.")
                continue

            # get response from agent 
            print("\nAssistant: ", end="", flush=True)

            try:
                #run the agent with user input (memory handling is automatic)
                response = await agent.run(user_input)
                print(response)
            except Exception as e:
                print(f"\nAn error occurred: {e}")

    finally:
        #clean up
        if client and client.sessions:
            await client.close_all_sessions()
    
        
if __name__ == "__main__":
    asyncio.run(run_memory_chat())
    
    