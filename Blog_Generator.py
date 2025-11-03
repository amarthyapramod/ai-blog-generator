
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.prompts import PromptTemplate
from langchain.tools import Tool
import os, random, time
from langchain.utilities import SerpAPIWrapper

class BlogGenerator:
    """
    A simple blog generator that uses an agent with tools
    
    The agent can:
    - Search Wikipedia for factual information
    - Search the web for current information
    - Generate a structured blog post
    """
    
    def __init__(self, api_key=None):
        """
        Args:
            api_key: Your OpenAI API key (optional if set in environment)
        """
        # Set API key if provided
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        
        #Setup the LLM, tools & agent
        self.llm=ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.7, request_timeout=20)
        self.tools = self._create_tools()
        self.agent = self._create_agent()

        #SerpAPI search count to not exceed the free tier limits
        self.serpapi_count = 0
        #To keep track of responses in case the agents exceeds the max iters or time limit
        self.run_log=[]

    def _summarize_text(self, text, limit=1500):
        """Summarize long text to fit token limits automatically"""
        try:
            if len(text) > limit:
                print("Summarizing long tool output...")
                summary = self.llm.invoke(f"Summarize this text briefly (under {limit} characters) without losing valuable data:\n{text[:4000]}").content
                self.run_log.append(summary)
                return summary
        except Exception as e:
                print(f"Summarization failed: {e}")
                self.run_log.append(text[:limit])
                return text[:limit]
        self.run_log.append(text)
        return text
    
    def _create_tools(self):
        "Returns: a list of tools that agent can use"
        tools = []
        SERPAPI_LIMIT = 5
        
        # Tool 1: Wikipedia for: Facts, definitions, history
        wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(doc_content_chars_max=4000))
        def safe_wikipedia(query):
            """Wikipedia with light delay and summarized text of output"""
            time.sleep(1)
            result=wikipedia.run(query)
            return self._summarize_text(result)
        
        tools.append(Tool(
            name="Wikipedia",
            func=safe_wikipedia,
            description="Use this to get factual information from Wikipedia. Input should be a search term."
        ))

        # Tool 2: Web Search for: Current events, recent information
        ddg_search = DuckDuckGoSearchRun()

        def safe_duckduckgo(query):
            """DuckDuckGo with random delay and summarized text of output"""
            time.sleep(random.uniform(3, 5))  # avoid captchas
            try:
                result=ddg_search.run(query)
                return self._summarize_text(result)
            except Exception as e:
                err_msg=f"DuckDuckGo failed ({e}), try using SerpAPI Search instead..."
                print(err_msg)
                return err_msg
            
        tools.append(Tool(
            name="DuckDuckGo Search",
            func=safe_duckduckgo,
            description="Use this to search the web for current information. Input should be a search query."
        ))

        #Tool 3: Alternative Web Search for: current events and recent information if duck duck go fails
        serpapi_search = SerpAPIWrapper()
        def safe_serpapi(query: str):
            """SerpAPI with quota tracking and summarized text of output"""
            time.sleep(2)
            if self.serpapi_count >= SERPAPI_LIMIT:
                err_msg=f"SerpAPI limit reached — fall back to Wikipedia"
                return err_msg
            self.serpapi_count += 1
            try:
                result=serpapi_search.run(query)
                return self._summarize_text(result)
            except Exception as e:
                err_msg=f"SerpAPI failed ({e}), fall back to Wikipedia..."
                return err_msg
        
        tools.append(Tool(
            name="SerpAPI Search",
            func=safe_serpapi,
            description="Use if DuckDuckGo fails. Search the web for current information. Input should be a search query."
        ))
        
        return tools
    
    def _create_agent(self):
        """
        The agent uses the LLM and the tools (Wikipedia, Search)
        """
        
        # This is the prompt that tells the agent what to do
        template = """You are a blog writer. Your job is to write a complete, well researched blog post. The current year is 2025.
You have access to the following tools:{tools}
IMPORTANT LIMITS:
- You have limited tool calls for SerpAPI Search (max 5)
- Use SerpAPI only when DuckDuckGo or Wikipedia fail
- Use tools wisely - get the most important information first
- If a tool times out or fails, use what you already have
Use this format:
Question: the blog topic
Thought: think about what information you need
Action: the tool to use, must be one of [{tool_names}]
Action Input: what to search for
Observation: the result from the tool
... (repeat Thought/Action/Observation as needed)
Thought: I now have enough information to write the blog
Final Answer: the complete blog post

IMPORTANT: Your Final Answer must be a complete blog post with these sections:
1. # Heading (clear and engaging title)
2. ## Introduction (2-3 paragraphs introducing the topic)
3. ## Main Content (2-3 sections with detailed information)
4. ## Summary (concluding thoughts and key takeaways)

Question: {input}
Thought: {agent_scratchpad}"""

        # Create the prompt template
        prompt = PromptTemplate.from_template(template)
        
        # Create the agent
        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,  # Show what the agent is doing
            handle_parsing_errors=True,  # Handle errors gracefully
            max_iterations=15,  # Limit iterations to prevent runaway
            max_execution_time=300,
            early_stopping_method="force"
        )
        
        return agent_executor
    
    def generate_blog(self, topic):
        """
        Args: topic: The blog topic (string)  
        Returns: The generated blog as a string
        """
        print(f"\nGenerating blog about: {topic}\n")
        print("="*60)
        
        try:
            # Run the agent
            result = self.agent.invoke({"input": topic})
            blog = result["output"]

            # Handle incomplete responses
            if not blog or "Agent stopped" in blog or "iteration limit" in blog:
                print("Agent stopped early — generating summary blog instead.")
                partial_context = str(result)
                print("*"*60,"\n",partial_context,"\n","*"*60)
                self.run_log.append(str(partial_context))
                combined_contexts = [str(item) for item in self.run_log] #make sure that every element is str
                summary_text = self._recursive_summarize(combined_contexts) #make a summary of all the context combined
                blog = self._summarize_partial_result(topic, summary_text) #make blog with the above context as input
            
            print("="*60)
            print("\nBlog generated successfully!\n")
            
            return blog
            
        except Exception as e:
            if self.run_log:
                combined_contexts = [str(item) for item in self.run_log]
                summary_text = self._recursive_summarize(combined_contexts)
                blog = self._summarize_partial_result(topic, summary_text)
            print(f"Error: {e}")
            return None
    
    def _recursive_summarize(self, texts, max_chars=4000):
        """
        Args: list of string
        Returns: string that summarizes the texts
        """
        if not texts:
            return ""
        round_num = 1
        while len(texts) > 1:
            print(f"Summarization round {round_num} ({len(texts)} segments)")
            new_texts = []
            for i in range(0, len(texts), 2):  # summarize pairs
                pair = "\n\n".join(texts[i:i+2])
                if len(pair) > max_chars:
                    pair = pair[:max_chars]
                try:
                    prompt = f"Summarize the following clearly and concisely:\n\n{pair}"
                    summary = self.llm.invoke(prompt).content.strip()
                    new_texts.append(summary)
                except Exception as e:
                    print(f"Summarization failed at round {round_num}: {e}")
                    new_texts.append(pair[:max_chars])
            texts = new_texts
            round_num += 1
        print("Recursive summarization complete.")
        return texts[0]

    def _summarize_partial_result(self, topic, partial_text):
        """
        Fallback summarization step using the LLM directly.
        Args: takes topic(string) and context(string) as input
        Returns: blog(text) generated using partial_text as context
        """
        fallback_prompt = f"""
You are a professional AI blog writer.

The user asked for a blog about: "{topic}".

Here is some partial or incomplete information gathered by your tools:
---
{partial_text[:4000]}
---

Write a well-structured blog based on what you can infer.
Include these sections:
# Heading
## Introduction
## Main Content
## Summary
If you don't have enough info, fill in with general knowledge.
"""
        response = self.llm.invoke(fallback_prompt)
        return response.content.strip()


def main():
    """
    how to use the blog generator
    """
    
    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("ERROR: Please set GOOGLE_API_KEY environment variable")
        return
    
    print("\n","="*60,"\n")
    print("BLOG GENERATOR","\n")
    print("="*60,"\n")
    
    # Step 1: Create the generator
    print("Step 1: Initializing blog generator...")
    generator = BlogGenerator()
    print("✓ Generator ready!\n")
    
    # Step 2: Choose a topic
    topic=input("Please enter the topic for generating blog: ")
    if topic=="":
        topic = "AI in Healthcare"
    print(f"Step 2: Topic selected: {topic}\n")
    
    # Step 3: Generate the blog
    print("Step 3: Generating blog (this takes 30-60 seconds)...\n")
    blog = generator.generate_blog(topic)
    
    # Step 4: Display the result
    if blog:
        print("\n" + "="*60)
        print("GENERATED BLOG:")
        print("="*60 + "\n")
        print(blog)
        
        # Step 5: Save to file
        topic_joined="_".join(topic.strip().split())
        filename = f"{topic_joined}_blog.md"
        with open(filename, 'w') as f:
            f.write(blog)
        print(f"\n✓ Blog saved to {filename}")
    else:
        print("\n✗ Blog generation failed")

if __name__ == "__main__":
    main()