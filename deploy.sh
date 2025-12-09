#!/bin/bash

echo "🚀 Deploying RAG Document Intelligence Pipeline to GitHub"
echo ""

# Create GitHub repository (you'll need to do this manually or via GitHub web UI)
echo "Step 1: Create repository on GitHub"
echo "Go to: https://github.com/new"
echo "Repository name: rag-document-intelligence"
echo "Description: RAG Document Intelligence Pipeline with AWS Bedrock & LangChain - 40% latency reduction"
echo "Public repository"
echo ""
echo "Press Enter after creating the repository..."
read

# Add remote and push
echo "Step 2: Pushing code to GitHub..."
git remote add origin https://github.com/gogabrielordonez/rag-document-intelligence.git
git push -u origin main

echo ""
echo "✅ Deployment complete!"
echo "Repository: https://github.com/gogabrielordonez/rag-document-intelligence"
