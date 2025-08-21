
from django.http import StreamingHttpResponse
from django.shortcuts import render
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread
import os
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

# Global variables for model caching
_model = None
_tokenizer = None


conversation_history = {}
MAX_HISTORY_LENGTH = 20

def get_model_and_tokenizer():
    """
    Lazy loading and caching of model and tokenizer
    Only loads once per Django process
    """
    global _model, _tokenizer
    
    if _model is None or _tokenizer is None:
        print("Loading model and tokenizer... (This happens only once)")
        model_name = "mistralai/Mistral-7B-Instruct-v0.2"
        
        _tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
        _model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            load_in_4bit=True,
            token=hf_token,
            torch_dtype=torch.float16,
        )
        
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
            
        print("Model loaded and cached successfully!")
    
    return _model, _tokenizer

def get_session_id(request):
    """
    Get or create a session ID for conversation tracking
    """
    if not request.session.session_key:
        request.session.create()
    return request.session.session_key

def add_to_conversation(session_id, role, content):
    """
    Add a message to conversation history with sliding window
    """
    if session_id not in conversation_history:
        conversation_history[session_id] = []
    
    conversation_history[session_id].append({
        "role": role,
        "content": content
    })
    
    # Implement sliding window - keep only last MAX_HISTORY_LENGTH messages
    if len(conversation_history[session_id]) > MAX_HISTORY_LENGTH:
        conversation_history[session_id] = conversation_history[session_id][-MAX_HISTORY_LENGTH:]

def get_conversation_history(session_id):
    """
    Get conversation history for a session
    """
    return conversation_history.get(session_id, [])

def format_mistral_prompt(history, current_user_input):
    """
    Format conversation for Mistral-7B-Instruct with proper sliding window history
    This now ACTUALLY uses the conversation history
    """
    system_msg = "You are a helpful, friendly AI assistant. Give clear, concise responses based on our conversation history."
    
    # Start with system message
    prompt = f"<s>[INST] {system_msg}"
    
    # Add conversation history if it exists
    if history:
        prompt += "\n\nConversation history:\n"
        for msg in history:
            if msg["role"] == "user":
                prompt += f"User: {msg['content']}\n"
            elif msg["role"] == "assistant":
                prompt += f"Assistant: {msg['content']}\n"
    
    # Add current user input
    prompt += f"\nCurrent question: {current_user_input} [/INST]"
    
    return prompt

def clean_response(response_text, prompt_text):
    """
    Clean the generated response by removing prompt artifacts
    """
    # Remove the original prompt if present
    if prompt_text and prompt_text in response_text:
        response_text = response_text.replace(prompt_text, "").strip()
    
    # Remove instruction tokens
    response_text = response_text.replace("[/INST]", "").replace("[INST]", "")
    response_text = response_text.replace("<s>", "").replace("</s>", "")
    
    # Remove common artifacts
    lines = response_text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if line and not (
            line.startswith('User:') or 
            line.startswith('Assistant:') or
            line.startswith('Human:') or
            line.startswith('AI:') or
            line.startswith('Current question:') or
            line.startswith('Conversation history:') or
            '[INST]' in line or
            '[/INST]' in line or
            line.startswith('<s>') or
            line.startswith('</s>') or
            line == 'U' or
            line in ['', ' ']
        ):
            cleaned_lines.append(line)
    
    result = '\n'.join(cleaned_lines).strip()
    
    # Remove any repeated content (basic deduplication)
    sentences = result.split('. ')
    unique_sentences = []
    seen = set()
    
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and sentence not in seen and len(sentence) > 5:
            seen.add(sentence)
            unique_sentences.append(sentence)
    
    if unique_sentences:
        result = '. '.join(unique_sentences)
        if not result.endswith('.') and not result.endswith('!') and not result.endswith('?'):
            result += '.'
    
    return result

def home(request):
    return render(request, "chat1/home.html")

def chat(request):
    user_input = request.GET.get("question", "")
    if not user_input:
        return StreamingHttpResponse(iter(["Error: No input from user."]), content_type="text/plain")

    # Get cached model and tokenizer
    model, tokenizer = get_model_and_tokenizer()

    # Get session ID for this conversation
    session_id = get_session_id(request)
    
    # CLEAR CONVERSATION IF USER SAYS "clear" or "reset"
    if user_input.lower().strip() in ['clear', 'reset', 'new conversation', 'start over']:
        if session_id in conversation_history:
            del conversation_history[session_id]
        return StreamingHttpResponse(iter(["Conversation cleared! How can I help you?"]), content_type="text/plain")
    
    # Get conversation history (sliding window will be applied automatically)
    history = get_conversation_history(session_id)
    
    # Create prompt with history - NOW ACTUALLY INCLUDES HISTORY
    conversation_prompt = format_mistral_prompt(history, user_input)
    
    print(f"DEBUG - Session ID: {session_id}")
    print(f"DEBUG - History length: {len(history)} messages")
    print(f"DEBUG - Full conversation history:")
    for i, msg in enumerate(history):
        print(f"  {i+1}. {msg['role']}: {msg['content'][:100]}...")
    print(f"DEBUG - Prompt length: {len(conversation_prompt)} chars")
    print(f"DEBUG - Prompt preview:\n{conversation_prompt[:500]}...\n" + "="*50)

    # Add user message to history BEFORE generation
    add_to_conversation(session_id, "user", user_input)

    # Tokenize with proper truncation
    inputs = tokenizer(
        conversation_prompt, 
        return_tensors="pt",
        truncation=True,
        max_length=3072,  # Increased context window for history
        padding=False
    ).to(model.device)

    # Setup streaming
    streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=200,  # Allow longer responses
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
        repetition_penalty=1.1,
    )

    # Start generation in separate thread
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    def token_stream():
        accumulated_response = ""
        response_content = ""
        prompt_finished = False
        
        for new_token in streamer:
            accumulated_response += new_token
            
            # Check if we've finished the prompt and started the actual response
            if not prompt_finished:
                if "[/INST]" in accumulated_response:
                    # Find the last occurrence of [/INST] to get the current response
                    last_inst_idx = accumulated_response.rfind("[/INST]")
                    response_content = accumulated_response[last_inst_idx + 7:].strip()  # +7 for len("[/INST]")
                    prompt_finished = True
                    
                    # Yield any content we have after [/INST] if it's new content
                    if response_content and response_content.strip():
                        yield response_content
                continue
            
            # Once prompt is finished, stream each new token immediately
            if prompt_finished:
                # Clean the token before streaming
                clean_token = new_token.replace("</s>", "").replace("<s>", "").replace("[INST]", "").replace("[/INST]", "")
                if clean_token and clean_token.strip():
                    response_content += clean_token
                    yield clean_token
        
        # Save the final cleaned response to history
        final_response = response_content.strip()
        final_response = clean_response(final_response, "")
        
        if final_response and len(final_response) > 3:
            add_to_conversation(session_id, "assistant", final_response)
            print(f"DEBUG - Response saved to history: {final_response[:100]}...")
            print(f"DEBUG - Current history length: {len(get_conversation_history(session_id))} messages")

    return StreamingHttpResponse(token_stream(), content_type="text/plain")

def clear_conversation(request):
    """
    Clear conversation history for current session
    """
    session_id = get_session_id(request)
    if session_id in conversation_history:
        del conversation_history[session_id]
    
    return StreamingHttpResponse(iter(["Conversation cleared!"]), content_type="text/plain")

def get_conversation_stats(request):
    """
    View to see conversation stats and history (for debugging)
    """
    session_id = get_session_id(request)
    history = get_conversation_history(session_id)
    
    stats = {
        "session_id": session_id,
        "message_count": len(history),
        "max_history_length": MAX_HISTORY_LENGTH,
        "messages": history
    }
    
    import json
    return StreamingHttpResponse(
        iter([json.dumps(stats, indent=2)]), 
        content_type="application/json"
    )


# from django.http import StreamingHttpResponse, JsonResponse
# from django.shortcuts import render
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
# from threading import Thread
# import os
# import re
# import json
# from dotenv import load_dotenv

# load_dotenv()
# hf_token = os.getenv("HF_TOKEN")

# # Global variables for model caching
# _model = None
# _tokenizer = None

# # In-memory conversation storage using sliding window
# # Format: {session_id: [{"role": "user/assistant", "content": "text"}, ...]}
# conversation_history = {}
# MAX_HISTORY_LENGTH = 12  

# def get_model_and_tokenizer():
#     """
#     Lazy loading and caching of model and tokenizer
#     Only loads once per Django process
#     """
#     global _model, _tokenizer
    
#     if _model is None or _tokenizer is None:
#         print("Loading model and tokenizer... (This happens only once)")
#         model_name = "mistralai/Mistral-7B-Instruct-v0.2"
        
#         _tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
#         _model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             device_map="auto",
#             load_in_4bit=True,
#             token=hf_token,
#             torch_dtype=torch.float16,
#         )
        
#         if _tokenizer.pad_token is None:
#             _tokenizer.pad_token = _tokenizer.eos_token
            
#         print("Model loaded and cached successfully!")
    
#     return _model, _tokenizer

# def get_session_id(request):
#     """
#     Get or create a session ID for conversation tracking
#     """
#     if not request.session.session_key:
#         request.session.create()
#     return request.session.session_key

# def add_to_conversation(session_id, role, content):
#     """
#     Add a message to conversation history with sliding window
#     """
#     if session_id not in conversation_history:
#         conversation_history[session_id] = []
    
#     conversation_history[session_id].append({
#         "role": role,
#         "content": content
#     })
    
#     # Implement sliding window - keep only last MAX_HISTORY_LENGTH messages
#     if len(conversation_history[session_id]) > MAX_HISTORY_LENGTH:
#         conversation_history[session_id] = conversation_history[session_id][-MAX_HISTORY_LENGTH:]

# def get_conversation_history(session_id):
#     """
#     Get conversation history for a session
#     """
#     return conversation_history.get(session_id, [])

# def format_mistral_prompt(history, current_user_input):
#     """
#     Enhanced prompt formatting that encourages structured responses with markdown
#     """
#     system_msg = """You are a helpful AI assistant. Format your responses using markdown for better readability:

# - Use **bold** for important points
# - Use `code` for inline code or technical terms
# - Use ```language blocks for code examples
# - Use bullet points (-) or numbered lists (1.) when appropriate
# - Use headers (## Header) for organizing longer responses
# - Use > for quotes or important notes

# Be clear, concise, and well-formatted in your responses."""
    
#     # Start with system message
#     prompt = f"<s>[INST] {system_msg}"
    
#     # Add conversation history if it exists
#     if history:
#         prompt += "\n\nConversation history:\n"
#         for msg in history:
#             if msg["role"] == "user":
#                 prompt += f"User: {msg['content']}\n"
#             elif msg["role"] == "assistant":
#                 prompt += f"Assistant: {msg['content']}\n"
    
#     # Add current user input
#     prompt += f"\nCurrent question: {current_user_input} [/INST]"
    
#     return prompt

# def clean_and_format_response(response_text, prompt_text=""):
#     """
#     Enhanced cleaning with markdown formatting preservation
#     """
#     # Remove the original prompt if present
#     if prompt_text and prompt_text in response_text:
#         response_text = response_text.replace(prompt_text, "").strip()
    
#     # Remove instruction tokens
#     response_text = response_text.replace("[/INST]", "").replace("[INST]", "")
#     response_text = response_text.replace("<s>", "").replace("</s>", "")
    
#     # Remove common artifacts but preserve markdown formatting
#     lines = response_text.split('\n')
#     cleaned_lines = []
    
#     for line in lines:
#         original_line = line
#         line = line.strip()
        
#         # Skip unwanted lines
#         if (line and not (
#             line.startswith('User:') or 
#             line.startswith('Assistant:') or
#             line.startswith('Human:') or
#             line.startswith('AI:') or
#             line.startswith('Current question:') or
#             line.startswith('Conversation history:') or
#             '[INST]' in line or
#             '[/INST]' in line or
#             line.startswith('<s>') or
#             line.startswith('</s>') or
#             line == 'U' or
#             (line in ['', ' '] and not original_line.startswith('   '))  # Preserve code block spacing
#         )):
#             # Preserve original line formatting for code blocks and lists
#             if (line.startswith('```') or line.startswith('- ') or 
#                 line.startswith('* ') or re.match(r'^\d+\.', line) or
#                 line.startswith('  ') or line.startswith('\t') or
#                 line.startswith('#')):
#                 cleaned_lines.append(original_line.rstrip())
#             else:
#                 cleaned_lines.append(line)
    
#     result = '\n'.join(cleaned_lines).strip()
    
#     # Basic cleanup while preserving markdown
#     result = re.sub(r'\n\s*\n\s*\n', '\n\n', result)  # Remove excessive newlines
#     result = re.sub(r'^\s+', '', result, flags=re.MULTILINE)  # Remove leading spaces except for code
    
#     return result

# def post_process_markdown(text):
#     """
#     Post-process to ensure better markdown formatting
#     """
#     # Ensure code blocks are properly formatted
#     text = re.sub(r'```(\w+)?\s*\n', r'```\1\n', text)
    
#     # Ensure proper spacing around headers
#     text = re.sub(r'\n(#{1,6}[^#\n]+)\n', r'\n\n\1\n\n', text)
    
#     # Ensure proper list formatting
#     text = re.sub(r'\n(-|\*|\d+\.)\s', r'\n\n\1 ', text)
    
#     # Clean up excessive newlines again
#     text = re.sub(r'\n{3,}', '\n\n', text)
    
#     return text.strip()

# def home(request):
#     return render(request, "chat1/home.html")

# def chat(request):
#     user_input = request.GET.get("question", "")
#     if not user_input:
#         return StreamingHttpResponse(iter(["Error: No input from user."]), content_type="text/plain")

#     # Get cached model and tokenizer
#     model, tokenizer = get_model_and_tokenizer()

#     # Get session ID for this conversation
#     session_id = get_session_id(request)
    
#     # CLEAR CONVERSATION IF USER SAYS "clear" or "reset"
#     if user_input.lower().strip() in ['clear', 'reset', 'new conversation', 'start over']:
#         if session_id in conversation_history:
#             del conversation_history[session_id]
#         return StreamingHttpResponse(iter(["**Conversation cleared!** How can I help you?"]), content_type="text/plain")
    
#     # Get conversation history (sliding window will be applied automatically)
#     history = get_conversation_history(session_id)
    
#     # Create prompt with history - NOW ACTUALLY INCLUDES HISTORY
#     conversation_prompt = format_mistral_prompt(history, user_input)
    
#     print(f"DEBUG - Session ID: {session_id}")
#     print(f"DEBUG - History length: {len(history)} messages")
#     print(f"DEBUG - Full conversation history:")
#     for i, msg in enumerate(history):
#         print(f"  {i+1}. {msg['role']}: {msg['content'][:100]}...")
#     print(f"DEBUG - Prompt length: {len(conversation_prompt)} chars")
#     print(f"DEBUG - Prompt preview:\n{conversation_prompt[:500]}...\n" + "="*50)

#     # Add user message to history BEFORE generation
#     add_to_conversation(session_id, "user", user_input)

#     # Tokenize with proper truncation
#     inputs = tokenizer(
#         conversation_prompt, 
#         return_tensors="pt",
#         truncation=True,
#         max_length=3072,
#         padding=False
#     ).to(model.device)

#     # Setup streaming
#     streamer = TextIteratorStreamer(tokenizer, skip_special_tokens=True)

#     generation_kwargs = dict(
#         **inputs,
#         max_new_tokens=300,  # Increased for better formatted responses
#         temperature=0.7,
#         top_p=0.9,
#         do_sample=True,
#         pad_token_id=tokenizer.eos_token_id,
#         eos_token_id=tokenizer.eos_token_id,
#         streamer=streamer,
#         repetition_penalty=1.1,
#     )

#     # Start generation in separate thread
#     thread = Thread(target=model.generate, kwargs=generation_kwargs)
#     thread.start()

#     def token_stream():
#         accumulated_response = ""
#         response_content = ""
#         prompt_finished = False
        
#         for new_token in streamer:
#             accumulated_response += new_token
            
#             # Check if we've finished the prompt and started the actual response
#             if not prompt_finished:
#                 if "[/INST]" in accumulated_response:
#                     last_inst_idx = accumulated_response.rfind("[/INST]")
#                     response_content = accumulated_response[last_inst_idx + 7:].strip()
#                     prompt_finished = True
                    
#                     if response_content and response_content.strip():
#                         yield response_content
#                 continue
            
#             # Once prompt is finished, stream each new token immediately
#             if prompt_finished:
#                 clean_token = new_token.replace("</s>", "").replace("<s>", "").replace("[INST]", "").replace("[/INST]", "")
#                 if clean_token:
#                     response_content += clean_token
#                     yield clean_token
        
#         # Save the final cleaned and formatted response to history
#         final_response = clean_and_format_response(response_content)
#         final_response = post_process_markdown(final_response)
        
#         if final_response and len(final_response) > 3:
#             add_to_conversation(session_id, "assistant", final_response)
#             print(f"DEBUG - Formatted response saved: {final_response[:100]}...")

#     return StreamingHttpResponse(token_stream(), content_type="text/plain")

# def chat_json(request):
#     """
#     Alternative endpoint that returns JSON with formatted content
#     Useful if your frontend prefers structured responses
#     """
#     user_input = request.GET.get("question", "")
#     if not user_input:
#         return JsonResponse({"error": "No input provided"}, status=400)

#     # Similar logic as above but returns JSON
#     session_id = get_session_id(request)
#     model, tokenizer = get_model_and_tokenizer()
    
#     if user_input.lower().strip() in ['clear', 'reset', 'new conversation', 'start over']:
#         if session_id in conversation_history:
#             del conversation_history[session_id]
#         return JsonResponse({
#             "response": "**Conversation cleared!** How can I help you?",
#             "formatted": True,
#             "type": "system"
#         })
    
#     history = get_conversation_history(session_id)
#     conversation_prompt = format_mistral_prompt(history, user_input)
#     add_to_conversation(session_id, "user", user_input)

#     inputs = tokenizer(
#         conversation_prompt, 
#         return_tensors="pt",
#         truncation=True,
#         max_length=3072,
#         padding=False
#     ).to(model.device)

#     # Generate response (non-streaming for JSON)
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=300,
#             temperature=0.7,
#             top_p=0.9,
#             do_sample=True,
#             pad_token_id=tokenizer.eos_token_id,
#         )

#     # Decode response
#     response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     # Extract just the assistant's response
#     if "[/INST]" in response:
#         response = response.split("[/INST]")[-1].strip()
    
#     # Clean and format
#     formatted_response = clean_and_format_response(response)
#     formatted_response = post_process_markdown(formatted_response)
    
#     if formatted_response and len(formatted_response) > 3:
#         add_to_conversation(session_id, "assistant", formatted_response)
    
#     return JsonResponse({
#         "response": formatted_response,
#         "formatted": True,
#         "type": "assistant"
#     })

# def clear_conversation(request):
#     """
#     Clear conversation history for current session
#     """
#     session_id = get_session_id(request)
#     if session_id in conversation_history:
#         del conversation_history[session_id]
    
#     return StreamingHttpResponse(iter(["**Conversation cleared!**"]), content_type="text/plain")

# def get_conversation_stats(request):
#     """
#     View to see conversation stats and history (for debugging)
#     """
#     session_id = get_session_id(request)
#     history = get_conversation_history(session_id)
    
#     stats = {
#         "session_id": session_id,
#         "message_count": len(history),
#         "max_history_length": MAX_HISTORY_LENGTH,
#         "messages": history
#     }
    
#     return JsonResponse(stats, json_dumps_params={'indent': 2})