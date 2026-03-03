import streamlit as st
import pandas as pd
import os
import io
import time
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from langchain_groq import ChatGroq
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

# Set up page configurations
st.set_page_config(page_title="Data Assistant Agent", layout="wide", page_icon="📈")
st.title("🤖 ML Chatbot Agent - Data Assistant")
st.markdown("Upload a dataset and ask me to clean data, perform EDA, or generate visualizations!")

# Load environment variables
load_dotenv()
groq_api_key = os.environ.get("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file. Please add it to use the app.")
    st.stop()

# Layout
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload your CSV or Excel file", type=["csv", "xlsx"])

@st.cache_resource
def initialize_agent(df):
    llm = ChatGroq(
        temperature=0, 
        model_name="llama-3.3-70b-versatile", 
        api_key=groq_api_key
    )
    
    agent = create_pandas_dataframe_agent(
        llm, 
        df, 
        verbose=True, 
        allow_dangerous_code=True
    )
    return agent

if uploaded_file is not None:
    # Read the data
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
            
        st.session_state['df'] = df
        st.sidebar.success("File uploaded successfully!")
        
        with st.sidebar.expander("Preview Data"):
            st.dataframe(df.head())
            
    except Exception as e:
        st.sidebar.error(f"Error loading file: {e}")
        st.stop()

    if 'df' in st.session_state:
        agent = initialize_agent(st.session_state['df'])
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat messages from history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "image" in message:
                    st.image(message["image"])

        # Chat Input
        if prompt := st.chat_input("Ask a question about your data..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Setup plot file
            plot_file = "temp_plot.png"
            if os.path.exists(plot_file):
                os.remove(plot_file)
                
            enhanced_prompt = f"""
Query: {prompt}

IMPORTANT INSTRUCTIONS:
1. If you are asked to create a plot or visualization:
   - Use matplotlib or seaborn.
   - DO NOT use plt.show().
   - Instead, MUST save the plot to '{plot_file}' using plt.savefig('{plot_file}', bbox_inches='tight').
   - Clear the plot right after saving with plt.clf().
   - Tell me that the plot has been generated beautifully.
2. If you are asked to clean or manipulate data:
   - Apply the changes to the dataframe `df`.
   - Briefly summarize in words what changes were made. Do not print out the entire dataframe.
3. If I ask you a general question about the data, use python code to find the answer exactly.
"""

            with st.chat_message("assistant"):
                with st.spinner("Analyzing and executing..."):
                    try:
                        response = agent.invoke({"input": enhanced_prompt})
                        output_msg = response["output"]
                        
                        st.markdown(output_msg)
                        message_data = {"role": "assistant", "content": output_msg}

                        # Check if a plot was generated
                        if os.path.exists(plot_file):
                            st.image(plot_file)
                            # Convert to bytes for session state so it persists
                            with open(plot_file, "rb") as f:
                                img_bytes = f.read()
                            message_data["image"] = img_bytes
                            os.remove(plot_file)

                        st.session_state.messages.append(message_data)
                        
                    except Exception as e:
                        error_msg = f"Error executing task: {str(e)}"
                        st.error(error_msg)
else:
    st.info("👈 Please upload a dataset from the sidebar to begin.")
    st.markdown("""
    ### Features:
    - **Data Cleaning**: Handle missing values, drop duplicates, rename columns, change data types.
    - **EDA**: Get statistical summaries, correlation matrices, count unique values.
    - **Visualizations**: Generate bar charts, scatter plots, histograms, heatmaps!
    
    *Powered by Groq's LLaMA 3 70B & LangChain.*
    """)
