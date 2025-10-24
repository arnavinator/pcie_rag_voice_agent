# Standard library imports
import argparse
import os
from datetime import datetime

# Third-party imports
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from loguru import logger

# Pipecat framework imports for voice pipeline and LLM integration
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport

# AWS and Deepgram service integrations
from pipecat.services.aws.llm import AWSBedrockLLMService
from pipecat.services.aws.stt import AWSTranscribeSTTService
from pipecat.services.aws.tts import AWSPollyTTSService
from pipecat.services.aws_nova_sonic import AWSNovaSonicLLMService
from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams

# Strands agent framework imports
from strands import Agent, tool
from strands.models import BedrockModel

# Load environment variables from .env
load_dotenv(override=True)

# Configuration: AWS Bedrock Knowledge Base ID for PCIe endpoint documentation
KNOWLEDGE_BASE_ID = os.getenv("KB_ID")


class BedrockKnowledgeBaseClient:
    """
    Client for interacting with Amazon Bedrock Knowledge Base.
    Handles retrieval of PCIe endpoint documentation using hybrid search.
    """

    def __init__(self, knowledge_base_id: str):
        """Initialize Bedrock client with AWS credentials from environment."""
        self.knowledge_base_id = knowledge_base_id
        # Create AWS Bedrock Agent Runtime client for knowledge base queries
        self.bedrock_agent_runtime = boto3.client(
            "bedrock-agent-runtime",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )
        logger.info(
            f"Initialized Bedrock Knowledge Base client for KB: {knowledge_base_id}"
        )

    async def query_knowledge_base(self, query: str, max_results: int = 10) -> str:
        """
        Query the Bedrock Knowledge Base and return formatted response.
        Uses hybrid search (semantic + keyword) with fallback to semantic-only.

        async: This method makes HTTP API calls to AWS Bedrock which are I/O-bound operations.
        Using async prevents blocking the entire application while waiting for network responses.
        """
        # Directly calls AWS Bedrock Knowledge Base API
        try:
            logger.info(f"Querying knowledge base with: {query}")

            # Primary query using hybrid search (semantic + keyword)
            response = self.bedrock_agent_runtime.retrieve(
                knowledgeBaseId=self.knowledge_base_id,
                retrievalQuery={"text": query},
                retrievalConfiguration={
                    "vectorSearchConfiguration": {
                        "numberOfResults": max_results,
                        "overrideSearchType": "HYBRID",  # Use both semantic and keyword search
                    }
                },
            )

            # Extract and format the results
            results = response.get("retrievalResults", [])

            if not results:
                # Fallback: Try semantic-only search if hybrid returns no results
                logger.info(f"No results found, trying alternative query: {query}")
                alt_response = self.bedrock_agent_runtime.retrieve(
                    knowledgeBaseId=self.knowledge_base_id,
                    retrievalQuery={"text": query},
                    retrievalConfiguration={
                        "vectorSearchConfiguration": {
                            "numberOfResults": max_results,
                            "overrideSearchType": "SEMANTIC",  # Use semantich search only
                        }
                    },
                )
                results = alt_response.get("retrievalResults", [])

            if not results:
                return f"I couldn't find any information about '{query}' in the knowledge base."

            # Format the response with detailed information from top results
            formatted_response = f"Found {len(results)} result(s) for your query:\n\n"

            for i, result in enumerate(results[:5], 1):  # Show top 5 results
                content = result.get("content", {}).get("text", "")
                score = result.get("score", 0)
                source = (
                    result.get("location", {})
                    .get("s3Location", {})
                    .get("uri", "Unknown source")
                )
                # Debug output for development
                print(f"Result {i} of 5")
                print(content)
                print()

                if content:
                    content_length = 1000  # Truncate content to manageable length
                    truncated_content = content[:content_length]
                    if len(content) > content_length:
                        truncated_content += "..."

                    formatted_response += f"{i}. {truncated_content}\n"
                    formatted_response += f"   (Relevance: {score:.2f})\n\n"

            return formatted_response.strip()

        except ClientError as e:
            # Handle AWS service-specific errors
            error_msg = f"Error querying knowledge base: {e}"
            logger.error(error_msg)
            return f"I encountered an error while searching for '{query}'. Please try again or contact support if the issue persists."
        except Exception as e:
            # Handle unexpected errors
            error_msg = f"Unexpected error: {e}"
            logger.error(error_msg)
            return "I'm sorry, something went wrong while processing your request."


class StrandsAgent:
    """
    Wrapper for Strands agent framework that provides two main capabilities:
    1. Knowledge base search for PCIe-specific queries
    2. General AI responses using Bedrock LLM directly
    """
    def __init__(self):
        """Initialize the Strands agent with AWS Bedrock model and knowledge base client."""
        # Create AWS session for Bedrock access
        self.session = boto3.Session(
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION", "us-east-1"),
        )

        # Initialize Bedrock model (Nova Lite) for general responses
        self.bedrock_model = BedrockModel(
            model_id="amazon.nova-lite-v1:0", boto_session=self.session
        )
        # Initialize knowledge base client for PCIe-specific queries
        self.bedrock_client = BedrockKnowledgeBaseClient(KNOWLEDGE_BASE_ID)

        # Create Strands agent with two available tools
        self.agent = Agent(
            tools=[self.search_knowledge_base, self.general_query],   # LLM has two options for a prompt: search or general-knowledge
            model=self.bedrock_model,
            system_prompt="You are a search assistant and general question-answer assistant.",
        )

    @tool
    async def search_knowledge_base(self, query: str) -> str:
        """
        Tool for searching PCIe-specific information in the knowledge base.

        async: This method calls the async query_knowledge_base method which makes API calls.
        Must be async to use 'await' when calling other async functions.
        """
        # Wraps KB API call as a Strands tool for Nova Lite to use
        logger.info(f"Searching KnowledgeBase: {query}")
        # await: Wait for the knowledge base API call to complete before returning
        return await self.bedrock_client.query_knowledge_base(query)

    @tool
    async def general_query(self, question: str) -> str:
        """
        Tool for answering general questions using Bedrock model directly.

        async: This method makes API calls to AWS Bedrock for LLM inference.
        Async prevents blocking while waiting for AI model responses.
        """
        # Nova Lite answers directly without using knowledge base
        logger.info(f"Answering general question: {question}")
        try:
            # await: Wait for the Bedrock LLM API call to complete
            response = await self.bedrock_model.generate_async(
                messages=[{"role": "user", "content": question}], max_tokens=250
            )
            return response.content
        except Exception as e:
            logger.error(f"Error with general query: {e}")
            return "I can help answer general questions. What would you like to know?"

    def process_query(self, user_input: str) -> str:
        """Process user input through the Strands agent to determine appropriate response."""
        # Nova Lite decides how to respond: KB search vs. direct answer
        try:
            response = self.agent(user_input)
            return str(response)
        except Exception as e:
            logger.error(f"Error processing query with StrandsAgent: {e}")
            return "I'm sorry, I encountered an error processing your request."


# Function schema for Pipecat integration
search_function = FunctionSchema(
    name="search_knowledge_base",
    description="Search the knowledge base",
    properties={"query": {"type": "string"}},
    required=["query"],
)

# Tools configuration for the LLM service
tools = ToolsSchema(standard_tools=[search_function])


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """
    Main function that sets up and runs the voice agent pipeline.
    Integrates STT, LLM, TTS, and knowledge base services.

    async: This function orchestrates multiple async services (STT, LLM, TTS) and manages
    the async pipeline. Must be async to coordinate all async components.
    """
    logger.info("Starting Bedrock Knowledge Base Voice Agent with Strands")

    # Initialize the Strands agent for dual-mode responses
    strands_agent = StrandsAgent()
    logger.info(
        f"Initialized with Deepgram API Key: {os.getenv("DEEPGRAM_API_KEY")}"
    )

    # Configure Deepgram Speech-to-Text service
    stt = DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        live_options=LiveOptions(
            model="nova-3-general", language=Language.EN, smart_format=True
        ),
    )

    # Configure Deepgram Text-to-Speech service
    tts = DeepgramTTSService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        voice="aura-2-arcas-en",
        sample_rate=24000,
        encoding="linear16",
    )

    # Configure AWS Bedrock LLM service (Claude Haiku)
    llm = AWSBedrockLLMService(
        aws_region="us-east-1",
        model="us.anthropic.claude-3-5-haiku-20241022-v1:0",
    )

    # Function that Haiku calls when it decides to search
    # params are populated into FunctionCallParams object by Pipecat after it parses LLM's function call
    async def search_knowledge_base(params: FunctionCallParams):
        """
        Function called by LLM when it decides to search the knowledge base.
        Routes the query through Strands agent for processing.

        async: This function processes queries through the Strands agent which makes async API calls.
        Must be async to handle the callback system and await Strands agent responses.
        """
        query = params.arguments.get("query", "")

        if not query:
            # await: Wait for the callback to complete before returning
            await params.result_callback(
                {
                    "error": "No query provided",
                    "response": "Please let me know how I can help. I can search my knowledge base or use my general knowledge to do my best to answer your question.",
                }
            )
            return

        logger.info(f"Using Strands agent for: {query}")

        try:
            # Process query through Strands agent (which will choose between KB search or general response)
            response_text = strands_agent.process_query(query)

            # await: Wait for the result callback to complete
            await params.result_callback(
                {
                    "query": query,
                    "response": response_text,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "knowledge_base_id": KNOWLEDGE_BASE_ID,
                }
            )

        except Exception as e:
            logger.error(f"Error with Strands agent for {query}: {e}")
            # await: Wait for the error callback to complete
            await params.result_callback(
                {
                    "query": query,
                    "response": f"I encountered an error while searching for '{query}'. Please try again.",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "knowledge_base_id": KNOWLEDGE_BASE_ID,
                }
            )

    # Register the search function above (inside run_bot) with the LLM service (Haiku)
    llm.register_function("search_knowledge_base", search_knowledge_base)

    # System instruction that defines Tony's behavior and capabilities
    system_instruction = (
        "You are a helpful AI assistant named Tony who can help with questions regarding PCIe (Peripheral Component Interconnect Express) Endpoint specifications as well as general questions not related to PCIe. "
        "For PCIe endpoint related queries, use the search_knowledge_base function, which contains technical specifications for a few unique endpoints."
        "If a query is about a PCIe endpoint that was previously discussed, you may augment the query to add that additional context."
        " - Example: If the user says 'what is the Link Speed of the endpoint?' and the current conversation is about a GPU endpoint, you should augment the query to include 'GPU'."
        "If you have used the search_knowledge_base function, be sure to synthesize information in well formed dialogue."
        " - Example: If search_knowledge_base yields text such as 'Lane Count: x8 (8 lanes)\\n  Maximum Lane Width: x16' then don't list these facts back, but create good sentences such as 'this endpoint has 8 PCIe Lanes and the maximum configuration is a x16 width PCIe Link."
        "For queries not related to PCIe endpoints, use your general knowledge (you can answer directly without using the search function)."
        "You should never decline to answer a question. Always provide helpful information, and be sure to clarify if the information  "
        f"{AWSNovaSonicLLMService.AWAIT_TRIGGER_ASSISTANT_RESPONSE_INSTRUCTION}"
    )

    # Set up conversation context with system prompt and initial greeting
    context = OpenAILLMContext(
        messages=[
            {"role": "system", "content": system_instruction},
            {
                "role": "user",
                "content": "Start by saying exactly this: 'Hello! I'm Tony, ready to help you find information from my knowledge base about PCIe Endpoints, or answer any other general questions.' ",
            },
        ],
        tools=tools,
    )
    # Create context aggregator for managing conversation state
    context_aggregator = llm.create_context_aggregator(context)

    # Build the voice processing pipeline: input → STT → LLM → TTS → output
    pipeline = Pipeline(
        [
            transport.input(),           # Audio input from client
            stt,                        # Speech-to-text (Deepgram)
            context_aggregator.user(),  # Add user message to context
            llm,                        # LLM processing (Claude + function calls)
            tts,                        # Text-to-speech (Deepgram)
            transport.output(),         # Audio output to client
            context_aggregator.assistant(),  # Add assistant response to context
        ]
    )

    # Configure the pipeline task with performance settings
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,    # Allow user to interrupt agent
            enable_metrics=True,         # Collect performance metrics
            enable_usage_metrics=True,   # Collect usage statistics
        ),
    )

    # Handle client connection event
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        """
        Triggered when a client connects to start the conversation.

        async: This handler needs to queue frames to the pipeline, which requires async operations.
        Event handlers in Pipecat must be async to interact with the pipeline system.
        """
        logger.info("Client connected to Bedrock Knowledge Base Voice Agent")
        # await: Wait for the frame to be queued to the pipeline before continuing
        await task.queue_frames([LLMRunFrame()])
        # Trigger the first assistant response
        #await llm.trigger_assistant_response()

    # Handle client disconnection events
    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        """
        Triggered when a client disconnects from the session.

        async: Event handlers in Pipecat framework must be async for consistency
        and potential future async operations.
        """
        logger.info("Client disconnected from Bedrock Knowledge Base Voice Agent")

    @transport.event_handler("on_client_closed")
    async def on_client_closed(transport, client):
        """
        Triggered when a client closes the connection.

        async: This handler needs to cancel the async pipeline task, requiring async context.
        """
        logger.info("Client closed connection to Bedrock Knowledge Base Voice Agent")
        # await: Wait for the task cancellation to complete
        await task.cancel()

    # Run the pipeline with the configured task
    runner = PipelineRunner(handle_sigint=False)
    # await: Wait for the pipeline to complete execution (runs until client disconnects)
    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """
    Main bot entry point that configures transport and starts the voice agent.
    Supports both Daily.co and WebRTC transports.

    async: This function creates async transport and calls the async run_bot function.
    Entry point must be async to work with Pipecat's async architecture.
    """

    # Configure transport parameters for different connection types
    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),  # Voice Activity Detection
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),  # Voice Activity Detection
        ),
    }

    # await: Wait for async transport creation to complete
    transport = await create_transport(runner_args, transport_params)

    # await: Wait for the voice agent to complete execution
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    # Entry point for running the application
    from pipecat.runner.run import main
    logger.info(
        f"Initialized with Daily API Key: {os.getenv("DAILY_API_KEY")}"
    )

    # Start the Pipecat runner
    main()