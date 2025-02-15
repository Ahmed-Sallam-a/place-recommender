'''===============================================================================================
#             PACKAGES DEFINITION
# =============================================================================================== '''

# ============= FLASK Packages ==============
from flask import Flask
from flask import render_template
from flask import request
from flask import send_file

# ============= GeoPandas Packages and gdp file handling ==============
import geopandas as gpd
import folium
import os
import re

# ============= Langchain & LLM Handling ==============
from langchain_groq import ChatGroq
from langchain.chains import ConversationChain
from langchain.memory import ConversationSummaryMemory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_experimental.agents import create_pandas_dataframe_agent

from GROQ_API_KEY import secret_api_key
os.environ["GROQ_API_KEY"] = secret_api_key


# ============= Extras ==============
import pandas as pd
import ast

'''===============================================================================================
#             FLASK PROJECT INIT
# =============================================================================================== '''
# Set environment variable for GROQ
app = Flask(__name__)


'''===============================================================================================
#             LLM & PROMPT TEMPLATE DEFINITION  
# =============================================================================================== '''
# Define your LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
)

# Define the Recommender and Agent classes here (same as your original code)
prompt_template_Reco = PromptTemplate(
    input_variables=["user_message"],
    template="""
    You are a recommendation system powered by a large language model.
    Your task is to generate Python code that filters and sorts land properties based on specific criteria from a dataset with key attributes.

    The dataset includes the following columns:

    1. `Shape_Area_left` (Area of the Land)  -> [Continuous Numerical Values]
    2. `عدد_الادوار` (Number of Floors)
       - Options: ['ثلاثة_اربعة ادوار', 'دورين', 'دور', 'خمس ادوار_فاكثر']
    3. `نوع_الانشاء` (Type of Construction)
       - Options: ['حوائط حاملة', 'هيكلى', 'حجر', 'طوب لبن', 'اثار']
    4. `حالة_المبنى` (Building Condition)
       - Options: ['سليم', 'متصدع', 'اثار', 'متهدم']
    5. `خدمة_الكهرباء` (Electricity Service)
       - Options: ['متصل']
    6. `خدمة_مياة_الشرب` (Water Supply Service)
       - Options: ['متصل بشبكة', 'متصل بشكبة']
    7. `خدمة_الصرف_الصحى` (Sewage Service)
       - Options: ['متصل بشبكة متكاملة', 'وحدات منزلية', 'غير متصل']
    9. `سعر_الارض` (Land Price) -> [Continuous Numerical Values]
    10. `Density` (Population Density) -> [Continuous Numerical Values]

    You will generate a Python function named `fun` that filters the DataFrame based on user-provided criteria and returns the top 50 results.

    - Function Parameter:
        - `data` (pandas DataFrame): The dataset to filter.

    - Filtering Logic:
        - If the user specifies "large" or "small," use `data[Column name].mean()` as a threshold for filtering larger or smaller properties, respectively.
        - If the user provides a specific threshold, use that value instead for filtering.

    - Reasoning Logic:
        - For hospital: `Density`,`Shape_Area_left`,`عدد_الادوار`, minimize `سعر_الارض`.
        - For supermarket: Maximize `Density`,`Shape_Area_left`,`عدد_الادوار`, minimize `سعر_الارض`.
        - For home: Maximize `Density`,`Shape_Area_left`,`عدد_الادوار`, minimize `سعر_الارض`, and consider the number of floors for residential suitability.

    Ensure the generated code is correct, efficient, and structured as follows:

    - Function Name: `fun`
    - Parameters: `data` Important: Only `data` there is No More Parameters.
    - Return: Top 50 results sorted or filtered by the specified criteria.
    Finally keep in mind this notes :
      1- dont write any Examples usage.
      2- If the question has `roads` ignore it and don't include it in the code.
      3- Don't change any values in the Data Frame.
      4- use only the columns (features) above.
    User input: {user_message}
    """
)

chain_ForExtract_Reco = prompt_template_Reco | llm | StrOutputParser()
prompt_template_Roads = PromptTemplate(
    input_variables=["user_message"],
    template="""
    You are a recommendation system powered by a large language model.
    Your task is to generate Python code that filters and sorts land properties based on specific criteria from a dataset with key attributes.

    The dataset includes the following columns:

    1. `حالة_الرصف` means [(Pavement Condition)]
       - Options: ['مرصوف', 'غير مرصوف']
    2. `عرض_الطريق` -> [Continuous Numerical Values] means [(Road Width)]
       - Unique Values: [9, 2, 15, 4, 12, 6, 20, 18, 50]

    Only use this columns to not make any errors [حالة_الرصف,عرض_الطريق].

    You will generate a Python function named `fun2` that filters the DataFrame based on user-provided criteria and returns the top 20 results.

    - **Function Parameter**:
        - `data` (pandas DataFrame): The dataset to filter.

    - **Filtering Logic**:
        - If the user specifies "large" or "small," use `data[Column name].mean()` as a threshold for filtering larger or smaller properties, respectively.
        - If the user provides a specific threshold, use that value instead for filtering.

    - **Reasoning Logic**:
        - For all users, if not mentioned, maximize `عرض_الطريق`and make it `مرصوف` as possiable.

    Ensure the generated code is correct, efficient, and structured as follows:

    - **Function Name**: `fun2`
    - **Parameters**: `data` - Important: Only `data` there are No More Parameters.
    - **Return**: Top 20 results sorted or filtered by the specified criteria.

    Finally, don't write any example usage.
    And please use only the columns above `حالة_الرصف` and `عرض_الطريق` for filtering.
    And Don't change any values in the Data Frame
    User input: {user_message}
    """
)

chain_ForExtract_Roads = prompt_template_Roads | llm | StrOutputParser()

import re

'''===============================================================================================
#             RECOMMENDER CLASS  
# =============================================================================================== '''
# Uses the user_input as basis to LLM prompt to generate python code
class Recommender:
  def __init__(self,Chain):
    self.chain=Chain
  def invoke(self,user_input):
    res= self.chain.invoke({"user_message": user_input})
    matches = re.findall(r'```(.*?)```', res, re.DOTALL)
    if "python" in matches[0].strip():
      matches=matches[0].strip().replace("python","")
    if type(matches)==list:
      matches=matches[0]
    generated_code = f"""
    {matches}  # Clean the indentation and line breaks
    """
    return generated_code


'''===============================================================================================
#             AGENT CLASS
# =============================================================================================== '''
# Uses the Recommender to generate and execute Python code for filtering and combining GeoDataFrames

class Agent:
  def __init__(self,rec,rec_Roads,Roads,GDF):
    self.rec=rec
    self.rec_Roads=rec_Roads
    self.GDF=GDF.to_crs(epsg=4326)
    self.Roads=Roads.to_crs(epsg=4326)

  def invoke(self,user_input):
    local_context = {}
    res=self.rec.invoke(user_input)
    try:
        exec(res, globals(), local_context)
    except Exception as e:
        print(f"Error executing res: {e}")
    if 'fun' in local_context:
      resultsGDF = local_context['fun'](self.GDF.copy())

    #resultsGDF=fun(self.GDF.copy())
    resultsGDF=self.CombineGeoDF(resultsGDF.copy())

    res2=self.rec_Roads.invoke(user_input)


    try:
        exec(res2, globals(), local_context)
    except Exception as e:
        print(f"Error executing res2: {e}")
    if 'fun2' in local_context:
      resultsGDF = local_context['fun2'](resultsGDF.copy())

    return resultsGDF
  
  def CombineGeoDF(self,GDF_Phase_1):
    buffer_distance = 50

    combined_gdf_buffered = GDF_Phase_1.copy()
    combined_gdf_buffered['geometry'] = combined_gdf_buffered.geometry.buffer(buffer_distance)
    combined_gdf_buffered['resultsGDF_index'] = combined_gdf_buffered.index

    gdf_roads_buffered = self.Roads.copy()
    gdf_roads_buffered=gdf_roads_buffered.drop(["اسم_الطريق"],axis=1)
    gdf_roads_buffered=gdf_roads_buffered.dropna()
    gdf_roads_buffered['geometry'] = gdf_roads_buffered.geometry.buffer(buffer_distance)

    columns_to_keep = ['حالة_الرصف', 'عرض_الطريق']


    merged_gdf_with_roads = gpd.sjoin(combined_gdf_buffered,  gdf_roads_buffered[columns_to_keep+ ['geometry']],
                                        how='inner', predicate='intersects')
    merged_gdf_with_roads.reset_index(drop=True, inplace=True)

    for i, row in merged_gdf_with_roads.iterrows():
      # Get the index from the row
      resultsGDF_index = row["resultsGDF_index"]

      # Update the geometry in resultsGDF2 based on resultsGDF
      merged_gdf_with_roads.loc[i, "geometry"] = GDF_Phase_1.loc[resultsGDF_index, "geometry"]

    return merged_gdf_with_roads
  

'''===============================================================================================
#             MAP GENERATION FUNCTIONS
# =============================================================================================== '''

# Function to generate a map and return the Folium map object
def generate_map_old(user_input, gdf, roads):
    rec = Recommender(chain_ForExtract_Reco)
    rec_Roads = Recommender(chain_ForExtract_Roads)

    agent = Agent(rec, rec_Roads, roads, gdf)
    resultsGDF = agent.invoke(user_input)

    aswan_location = [24.09, 32.90]
    m = folium.Map(location=aswan_location, zoom_start=12)
    gdf_filtered = resultsGDF[resultsGDF.geometry.notnull()]

    def style_function(feature):
        return {
            'fillColor': 'red',
            'color': 'blue',
            'weight': 6,
            'opacity': 1,
            'fillOpacity': 0.5
        }

    for _, row in gdf_filtered.iterrows():
        folium.GeoJson(
            row['geometry'],
            style_function=style_function
        ).add_to(m)

    return m


# def filter_houses(gdf, user_query):
#     """Use an AI agent to filter houses based on a user query."""
#     llm = ChatGroq(temperature=0.2, model_name="llama-3.1-8b-instant")
#     agent = create_pandas_dataframe_agent(llm, gdf, verbose=True,allow_dangerous_code=True,handle_parsing_errors=True)
#     response = agent.run(f"Filter houses based on: {user_query} and output list of indexes without any context or words just list of indexes.First explore the data to get better results,if u want to use thresholds dont randoms it instead use the Mean.")
#     return response

def create_filter_prompt(user_query):
    """
    Creates a dynamic filter prompt based on the user's query and dataset.
    """

    prompt = f"""
    Filter houses based on: {user_query}
    - First, explore the dataset to understand the distribution of values. 
    - If using thresholds (e.g., price, area), use the mean instead of arbitrary values.
    - Output only a list of indexes, without any context or extra words.
    - Example output format: [3, 7, 15, 22, 38, 41, 57, 68, 79]
    """
    return prompt

def filter_houses(gdf, user_query):
    print(f"gdf: {gdf}")
    print(f"user_query: {user_query}")
    """Use an AI agent to filter houses based on a user query."""
    llm = ChatGroq(
          temperature=0.2,
          model_name="mixtral-8x7b-32768")
    agent = create_pandas_dataframe_agent(llm, gdf, verbose=True,allow_dangerous_code=True,handle_parsing_errors=True)
    filter_prompt = create_filter_prompt(user_query)
    response = agent.run(filter_prompt)
    print(response)
    return response


def generate_map(indexes:list,gdf):

    m = folium.Map(zoom_start=12)
    gdf_filtered = gdf.iloc[ast.literal_eval(indexes)]

    def style_function(feature):
        return {
            'fillColor': 'red',
            'color': 'blue',
            'weight': 6,
            'opacity': 1,
            'fillOpacity': 0.5
        }

    for _, row in gdf_filtered.iterrows():
        folium.GeoJson(
            row['geometry'],
            style_function=style_function
        ).add_to(m)

    return m


'''===============================================================================================
#             FLASK APPLICATION DEFINITION
# =============================================================================================== '''
use_The_uploaded_gdf=False

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"  # Folder to save uploaded files

# Ensure the upload folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
gdf_uploaded=None

# Add these global variables after the app initialization
user_messages = []
llm_responses = []

@app.route("/", methods=["GET", "POST"])
def index():
    global use_The_uploaded_gdf, user_messages, llm_responses
    uploaded_file_name = None

    if request.method == "POST":
        user_input = request.form.get("user_input", "")
        model_choice = request.form.get("model_choice", "default")
        
        if user_input:
            user_messages.append(user_input)
        
        # Load default GeoDataFrames
        gdf_file = gpd.read_file("combined_gdf.gpkg")
        roads_file = gpd.read_file('طرق.gdb.zip')
        gdf_file = gdf_file.drop(["index_right", "Shape_Length_right", "Shape_Length_left", "Shape_Area_right"], axis=1)

        if model_choice == "custom":
            if "gdp_file" not in request.files:
                return "Please upload a file first", 400
                
            file = request.files["gdp_file"]
            if file and file.filename.endswith(".zip"):
                file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(file_path)
                uploaded_file_name = file.filename
                try:
                    # gdf_uploaded = gpd.read_file(file_path)
                    # indexes = filter_houses(gdf_uploaded, user_input)
                    print("before indexes")
                    indexes = filter_houses(gdf_file, user_input)
                    # folium_map = generate_map(indexes, gdf_uploaded)
                    folium_map = generate_map(indexes, gdf_file)
                except Exception as e:
                    print(f"Error processing custom file: {e}")
                    # print(gdf_file, gdf_uploaded)
                    return "Error processing uploaded file", 400
            else:
                return "Please upload a valid .gdb.zip file", 400
        else:
            # Use default model
            folium_map = generate_map_old(user_input, gdf_file, roads_file)

        # Generate LLM response and append to responses list
        llm_response = llm.invoke(f"User input: {user_input} - Your task is only to provide a human-like response assume the map generated already dont say any information or numbers or facts.")
        llm_responses.append(llm_response.content)
        
        map_html = folium_map._repr_html_()

        # Rerendering the chat page
        return render_template(
           "index.html",
            map_html=map_html,
            uploaded_file_name=uploaded_file_name, 
            user_messages=user_messages,
            llm_responses=llm_responses
        )
    return render_template("index.html", map_html=None, uploaded_file_name=None, user_messages=[], llm_responses=[])

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)