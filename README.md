# 🚀 AWS Bedrock RAG Platform

![AWS](https://img.shields.io/badge/AWS-Bedrock-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Ready-green)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Ready-blue)

## Overview
Enterprise Retrieval-Augmented Generation platform using Amazon Bedrock, OpenSearch and FastAPI.

## Architecture
User -> FastAPI -> LangChain -> Amazon Bedrock
                         -> OpenSearch Vector Store

## Quick Start

```bash
docker build -t aws-bedrock-rag .
docker run -p 8000:8000 aws-bedrock-rag
```
