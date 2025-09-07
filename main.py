import os
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import json

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required for flash messages

# Configure Gemini API
google_api_key = "AIzaSyC7fgZbGBrmRqj-zP9t9B-szzAhxtV6-2k"

# Initialize the Gemini model
try:
    # Using the latest genai client with Gemini 2.5 Flash
    genai.configure(api_key=google_api_key)
    model = genai.GenerativeModel('gemini-2.5-flash')
    print("Successfully initialized Gemini 2.5 Flash model")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key, temperature=0.7)
    print("Successfully initialized LangChain with Gemini 2.5 Flash")
except Exception as e:
    print(f"Error initializing Gemini 2.5 Flash: {str(e)}")
    print("Falling back to gemini-pro")
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=google_api_key, temperature=0.7)
    except Exception as e:
        print(f"Failed to initialize any model: {str(e)}")
        raise

# Define the prompt template for blog generation
blog_prompt = PromptTemplate(
    input_variables=["category", "title", "subtitle", "keywords", "image_prompt"],
    template="""
    You are a professional blog writer. Write a detailed, engaging blog post with the following details:
    
    Category: {category}
    Title: {title}
    Subtitle: {subtitle}
    Keywords: {keywords}
    
    The blog post should be well-structured with an introduction, main content with sections, and a conclusion.
    Include relevant subheadings, bullet points, and paragraphs where appropriate.
    
    Also, provide 5 relevant hashtags for the blog post.
    
    Format the response as a JSON object with the following structure:
    {{
        "title": "Blog Title",
        "subtitle": "Blog Subtitle",
        "category": "Blog Category",
        "content": "Full blog content with HTML formatting",
        "hashtags": ["#hashtag1", "#hashtag2", ...],
        "image_prompt": "{image_prompt}"
    }}
    """
)

blog_chain = LLMChain(llm=llm, prompt=blog_prompt, output_key="blog_output")

@app.route('/')
def home():
    # Clear any previous flash messages when loading the home page
    session.pop('_flashes', None)
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate_blog():
    try:
        data = request.json
        
        # Validate input
        if not all(key in data for key in ['category', 'title', 'keywords', 'image_prompt']):
            flash('Please fill in all required fields', 'error')
            return jsonify({"success": False, "error": "Missing required fields"}), 400
            
        # Show loading message
        flash('Generating your blog post with Gemini AI. This may take a moment...', 'info')
        
        # Generate blog content using the direct model first
        try:
            response = model.generate_content(
                f"Write a blog post about {data['title']} in the {data['category']} category. "
                f"Keywords: {data['keywords']}. Include HTML formatting."
            )
            content = response.text
            blog_data = {
                "title": data['title'],
                "subtitle": data.get('subtitle', ''),
                "category": data['category'],
                "content": content,
                "hashtags": [f"#{data['category'].lower().replace(' ', '')}", "#blog", "#ai", "#writing", "#content"],
                "image_prompt": data['image_prompt']
            }
            flash('Blog post generated successfully!', 'success')
            return jsonify({"success": True, "data": blog_data})
            
        except Exception as e:
            print(f"Error generating content: {str(e)}")
            # Fallback to langchain if direct API fails
            result = blog_chain.run(
                category=data['category'],
                title=data['title'],
                subtitle=data.get('subtitle', ''),
                keywords=data['keywords'],
                image_prompt=data['image_prompt']
            )
            blog_data = json.loads(result.strip())
            flash('Blog post generated successfully!', 'success')
            return jsonify({"success": True, "data": blog_data})
        
    except json.JSONDecodeError:
        error_msg = "Error parsing the response. Please try again."
        flash(error_msg, 'error')
        return jsonify({"success": False, "error": error_msg}), 500
        
    except Exception as e:
        error_msg = f"An error occurred: {str(e)}"
        app.logger.error(f"Error generating blog: {error_msg}")
        flash('Failed to generate blog. Please try again later.', 'error')
        return jsonify({"success": False, "error": error_msg}), 500

if __name__ == '__main__':
    # Create necessary directories if they don't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    # Run the application
    app.run(debug=True, port=5000)