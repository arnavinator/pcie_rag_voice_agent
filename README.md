# PCIe RAG Voice Agent

An intelligent conversational AI system that provides voice-based access to PCIe (Peripheral Component Interconnect Express) endpoint specifications through Retrieval-Augmented Generation (RAG). This project demonstrates how to build a sophisticated voice agent that can answer technical questions about hardware specifications using natural language.

## 📖 Table of Contents

- [🎯 Project Overview](#-project-overview)
- [🏗️ Architecture](#️-architecture)
- [🧩 System Components](#-system-components)
- [📋 Prerequisites](#-prerequisites)
- [⚙️ Setup Instructions](#️-setup-instructions)
- [🚀 Usage](#-usage)
- [🛠️ Customization](#️-customization)

## 🎯 Project Overview

The PCIe RAG Voice Agent combines state-of-the-art voice processing, large language models, and vector search to create an interactive technical assistant. Users can ask questions about PCIe endpoints through voice input and receive detailed, contextually relevant responses.

### Key Features

- **Voice-First Interface**: Natural speech-to-text and text-to-speech powered by Deepgram
- **Intelligent Question Routing**: Strands agents automatically choose between knowledge base search and general knowledge from the LLM
- **Real-Time Conversation**: Communication interface managed through Daily.co
- **Advanced RAG**: AWS Bedrock Knowledge Base with Aurora PostgreSQL vector storage
- **Production-Ready Architecture**: Scalable pipeline orchestration with Pipecat

### Use Cases

- **Hardware Engineers**: Quick access to PCIe endpoint specifications during design
- **Technical Support**: Voice-enabled troubleshooting and specification lookup
- **Education**: Interactive learning about PCIe technology and hardware specs
- **Documentation**: Voice-based technical documentation system

## 🏗️ Architecture

The system uses a pipeline architecture orchestrated by Pipecat:

1. **Voice Input** → Deepgram STT → **Text Processing**
2. **LLM Decision** → Tool Selection (Knowledge Base vs General Knowledge)
3. **RAG Retrieval** → AWS Bedrock Knowledge Base → Aurora PostgreSQL
4. **Response Generation** → AWS Bedrock Claude → **Text Output**
5. **Voice Output** → Deepgram TTS → **Audio Response**

## 🧩 System Components

### Voice Processing
- **Deepgram Nova-3**: High-accuracy speech-to-text with smart formatting
- **Deepgram Aura-2**: Natural text-to-speech with low latency
- **Voice Activity Detection**: Silero VAD for optimal conversation flow

### AI & Language Models
- **AWS Bedrock Claude 3.5 Haiku**: Primary conversational AI model
- **AWS Nova Sonic**: Latency-optimized inference for real-time responses
- **Strands Agents**: Intelligent tool routing and execution framework

### RAG System
- **AWS Bedrock Knowledge Base**: Managed vector search and retrieval
- **Aurora PostgreSQL**: Vector storage with pgvector extension
- **Cohere Embed English v3**: High-quality text embeddings
- **Hybrid Search**: Combines semantic and keyword search strategies

### Orchestration & Transport
- **Pipecat**: Real-time AI pipeline framework for voice applications
- **Daily.co**: WebRTC transport for browser-based voice interaction
- **Pipeline Management**: Interruption handling, metrics, and usage tracking

## 📋 Prerequisites

### System Requirements
- **Python**: 3.12 or later
- **AWS CLI**: Installed and configured with appropriate permissions
- **PostgreSQL**: Client tools for database verification (optional)
- **Operating System**: macOS, Linux, or Windows with WSL

### Required AWS Services
- AWS Bedrock (Model access for Claude, Nova, and Cohere)
- Amazon S3 (Document storage)
- AWS Bedrock Knowledge Base
- Amazon Aurora PostgreSQL (with pgvector)
- AWS Secrets Manager
- AWS CloudFormation (for infrastructure deployment)

### API Keys Required
- **AWS Credentials**: Access key and secret for Bedrock, S3, and Aurora
- **Deepgram API Key**: For speech-to-text and text-to-speech services
- **Daily.co API Key**: For WebRTC room management

## ⚙️ Setup Instructions
### Project Structure
```
pcie_rag_voice_agent/
├── deepgram_bedrock_voice_agent_strands.py  # Main application
├── requirements.txt                         # Python dependencies
├── datasource/                              # Knowledge base documents
│   ├── nvme_ssd_controller.txt
│   ├── network_interface_card.txt
│   ├── gpu_graphics_accelerator.txt
│   ├── audio_processing_unit.txt
│   ├── fpga_development_card.txt
│   └── usb_host_controller.txt
└── README.md                                # This documentation
```

### 1. AWS Infrastructure Setup

#### Create S3 Bucket for Documents
```bash
# Set your preferred bucket name
export BUCKET_NAME="your-pcie-kb-bucket"

# Create the S3 bucket
aws s3 mb s3://$BUCKET_NAME
```

#### Deploy Knowledge Base Infrastructure
1. **Sign in to AWS Management Console** and navigate to AWS Bedrock
2. **Request Model Access** for:
   - Anthropic Claude 3.5 Haiku
   - Amazon Nova Lite/Sonic
   - Cohere Embed English v3
3. **Create S3 General Bucket**
4. **Create Knowledge Base**:
   - Data source: Amazon S3 bucket created in the previous step
   - Max tokens per chunk: 350
   - Overlap between chunks: 30%
   - Embedding model: Cohere Embed English v3
   - Vector store: Amazon Aurora PostgreSQL with pgvector to store vector embeddings

#### Configure Aurora PostgreSQL
The Knowledge Base creation will automatically deploy Aurora PostgreSQL. Note the connection details for verification steps.

### 2. Local Environment Setup

#### Clone and Setup Python Environment
```bash
# Navigate to the project directory
cd pcie_rag_voice_agent

# Create virtual environment
python3.12 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Configure Environment Variables
Create a `.env` file in the project root:

```bash
# AWS Configuration
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_REGION=us-east-1

# Knowledge Base ID (obtain from AWS Bedrock console)
KB_ID=your_knowledge_base_id

# Deepgram API Key
DEEPGRAM_API_KEY=your_deepgram_api_key

# Daily.co API Key
DAILY_API_KEY=your_daily_api_key
```

Load environment variables:
```bash
source .env
```

#### Configure PostgreSQL Connection (Optional Verification)
```bash
# Get Aurora connection details from CloudFormation
export PGHOST=$(aws cloudformation list-exports --query "Exports[?Name=='DBHost'].Value" --output text)
export PGPORT=$(aws cloudformation list-exports --query "Exports[?Name=='DBPort'].Value" --output text)
export PGDATABASE=postgres
export PGUSER=postgres
export PGPASSWORD=$(aws secretsmanager get-secret-value --secret-id apg-voiceai-secret --query SecretString --output text | jq -r .password)
```

### 3. Data Ingestion

#### Upload PCIe Documents to S3
```bash
# Get S3 bucket name from CloudFormation (if using infrastructure template)
export KB_BUCKET=$(aws cloudformation describe-stacks --stack-name voiceai --query "Stacks[0].Outputs[?OutputKey=='KBBucketName'].OutputValue" --output text)

# Create folder structure and upload documents
aws s3api put-object --bucket $KB_BUCKET --key kb-pcie-datasource/dataset --content-length 0
aws s3 cp datasource/ s3://$KB_BUCKET/kb-pcie-datasource/dataset/ --recursive

# Verify upload
aws s3 ls s3://$KB_BUCKET/kb-pcie-datasource/dataset/
```

#### Start Knowledge Base Ingestion
```bash
# Get Knowledge Base and Data Source IDs
export KB_ID=$(aws cloudformation describe-stacks --stack-name voiceai --query "Stacks[0].Outputs[?OutputKey=='KBVoiceAI'].OutputValue" --output text)
export DATA_SOURCE_ID=$(aws bedrock-agent list-data-sources --knowledge-base-id $KB_ID --query "dataSourceSummaries[0].dataSourceId" --output text)

# Start ingestion job
aws bedrock-agent start-ingestion-job --knowledge-base-id $KB_ID --data-source-id $DATA_SOURCE_ID

# Check ingestion status
aws bedrock-agent list-ingestion-jobs --knowledge-base-id $KB_ID --data-source-id $DATA_SOURCE_ID
```

### 4. Verification (Optional)

#### Test Database Connection
```bash
# Verify PostgreSQL connection
echo $PGHOST
psql -c "SELECT version();"

# Check vector embeddings table
psql -c "\d bedrock_knowledge_base"

# View sample embedded data
export PAGER=""
psql -c "SELECT chunks, substr(embedding::text,1,200) as embeddings FROM bedrock_knowledge_base LIMIT 1;"
```

## 🚀 Usage

### Starting the Voice Agent

#### Launch with Daily.co Transport
```bash
# Activate virtual environment
source venv/bin/activate

# Start the voice agent
python deepgram_bedrock_voice_agent_strands.py -t daily
```

The agent will:
1. Initialize all services (Deepgram, Bedrock, Daily.co)
2. Create a Daily.co room for voice interaction
3. Display connection URL in the console
4. Wait for client connections

#### Connecting to the Voice Agent
1. **Open the provided URL** in a modern web browser
2. **Allow microphone access** when prompted
3. **Start speaking** - the agent will respond with: "Hello! I'm Tony, ready to help you find information from my knowledge base about PCIe Endpoints, or answer any other general questions."

### Interacting with the Agent

#### Example Voice Queries
- **PCIe-Specific**: "What is the lane count for the GPU endpoint?"
- **Technical Details**: "Tell me about the power management states of the NVMe controller"
- **Comparisons**: "How does the bandwidth of the network card compare to the FPGA?"
- **General Questions**: "What is PCIe and how does it work?"

#### Agent Behavior
- **Automatic Routing**: Strands agents determine whether to search the knowledge base or use general knowledge
- **Context Awareness**: Remembers previous conversation context for follow-up questions
- **Natural Responses**: Synthesizes technical information into conversational language
- **Interruption Handling**: Supports natural conversation flow with interruptions

## 🛠️ Customization

### Modifying Voice Agent Behavior

#### Voice and Audio Settings
Edit `deepgram_bedrock_voice_agent_strands.py`:

```python
# Speech-to-Text Configuration
stt = DeepgramSTTService(
    api_key=os.getenv("DEEPGRAM_API_KEY"),
    live_options=LiveOptions(
        model="nova-3-general",  # Options: nova-3-general, nova-2, whisper
        language=Language.EN,    # Change language as needed
        smart_format=True        # Automatic punctuation and formatting
    ),
)

# Text-to-Speech Configuration
tts = DeepgramTTSService(
    api_key=os.getenv("DEEPGRAM_API_KEY"),
    voice="aura-2-arcas-en",    # Options: aura-1-*, aura-2-*, helios
    sample_rate=24000,          # Audio quality: 8000, 16000, 24000, 48000
    encoding="linear16",        # Audio format
)
```

#### LLM Model and Parameters
```python
# Primary LLM Service
llm = AWSBedrockLLMService(
    aws_region="us-east-1",
    model="us.anthropic.claude-3-5-haiku-20241022-v1:0",  # Change model
)

# Alternative: Use Nova Sonic for lower latency
# llm = AWSNovaSonicLLMService(
#     aws_region="us-east-1",
#     model="amazon.nova-lite-v1:0",
# )
```

#### System Prompts and Instructions
Modify the `system_instruction` variable to customize the agent's personality and behavior:

```python
system_instruction = (
    "You are a helpful AI assistant named [YOUR_NAME] who can help with questions regarding [YOUR_DOMAIN]. "
    "For [DOMAIN]-related queries, use the search_knowledge_base function. "
    "For other queries, use your general knowledge. "
    # Add your custom instructions here
)
```

#### Strands Agent Configuration
Customize the knowledge base search and general query behavior:

```python
class StrandsAgent:
    def __init__(self):
        # ... existing code ...
        self.agent = Agent(
            tools=[self.search_knowledge_base, self.general_query],
            model=self.bedrock_model,
            system_prompt="Your custom system prompt for tool selection",
        )
```

#### Voice Activity Detection
```python
# In the transport configuration
vad_analyzer=SileroVADAnalyzer(
    params=VADParams(
        confidence_threshold=0.6,    # Sensitivity to voice detection
        start_secs=0.2,             # Seconds of voice to start
        stop_secs=0.8,              # Seconds of silence to stop
    )
)
```

#### Pipeline Parameters
```python
# In PipelineTask configuration
params=PipelineParams(
    allow_interruptions=True,        # Enable conversation interruptions
    enable_metrics=True,             # Collect performance metrics
    enable_usage_metrics=True,       # Track token/API usage
)
```

### Customizing Data Sources

#### Replacing PCIe Documents
To use your own domain-specific content:

1. **Replace files in `datasource/`** with your own documents:
   ```bash
   # Remove existing PCIe documents
   rm datasource/*.txt

   # Add your domain-specific documents
   cp /path/to/your/documents/*.txt datasource/
   ```

2. **Supported formats**: `.txt`, `.pdf`, `.docx`, `.html`, `.md`

3. **Document guidelines**:
   - Clear, structured content works best
   - Include relevant headings and sections
   - Optimal chunk size: 200-500 words per section
   - Technical specifications should be well-formatted

4. **Re-upload and re-ingest**:
   ```bash
   # Clear existing S3 content
   aws s3 rm s3://$KB_BUCKET/kb-pcie-datasource/ --recursive

   # Upload new documents
   aws s3 cp datasource/ s3://$KB_BUCKET/kb-pcie-datasource/dataset/ --recursive

   # Start new ingestion job
   aws bedrock-agent start-ingestion-job --knowledge-base-id $KB_ID --data-source-id $DATA_SOURCE_ID
   ```

#### Knowledge Base Configuration
Adjust retrieval settings in `deepgram_bedrock_voice_agent_strands.py`:

```python
# In BedrockKnowledgeBaseClient.query_knowledge_base()
response = self.bedrock_agent_runtime.retrieve(
    knowledgeBaseId=self.knowledge_base_id,
    retrievalQuery={"text": query},
    retrievalConfiguration={
        "vectorSearchConfiguration": {
            "numberOfResults": 10,  # Adjust number of results
            "overrideSearchType": "HYBRID",  # HYBRID, SEMANTIC, or KEYWORD
        }
    },
)
```
