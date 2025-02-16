'''===============================================================================================
#             PACKAGES DEFINITION
# =============================================================================================== '''
import os
import re
import ast
import pandas as pd
import geopandas as gpd
import folium
from flask import Flask, render_template, request
from langchain_groq import ChatGroq
from langchain.chains import ConversationChain, LLMChain
from langchain.memory import ConversationSummaryMemory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_experimental.agents import create_pandas_dataframe_agent
from GROQ_API_KEY import secret_api_key

# Set environment variable for GROQ
os.environ["GROQ_API_KEY"] = secret_api_key

# Initialize Flask app
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Initialize global variables
user_messages = []
llm_responses = []

# Initialize LLM
llm = ChatGroq(model="llama-3.3-70b-versatile")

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

class Recommender:
    def __init__(self, chain):
        self.chain = chain

    def invoke(self, user_input):
        try:
            res = self.chain.invoke({"user_message": user_input})
            matches = re.findall(r'```(.*?)```', res, re.DOTALL)
            if matches:
                code = matches[0].strip()
                if code.startswith("python"):
                    code = code[6:].trip()
                return code
            return None
        except Exception as e:
            print(f"Recommender error: {e}")
            return None

class Agent:
    def __init__(self, rec, rec_Roads, Roads, GDF):
        self.rec = rec
        self.rec_Roads = rec_Roads
        self.GDF = GDF.to_crs(epsg=4326)
        self.Roads = Roads.to_crs(epsg=4326)

    def invoke(self, user_input):
        try:
            local_context = {}
            res = self.rec.invoke(user_input)
            if res:
                exec(res, globals(), local_context)
                if 'fun' in local_context:
                    resultsGDF = local_context['fun'](self.GDF.copy())
                    resultsGDF = self.CombineGeoDF(resultsGDF.copy())
                    
                    res2 = self.rec_Roads.invoke(user_input)
                    if res2:
                        exec(res2, globals(), local_context)
                        if 'fun2' in local_context:
                            resultsGDF = local_context['fun2'](resultsGDF.copy())
                    return resultsGDF
            return None
        except Exception as e:
            print(f"Agent error: {e}")
            return None

    def CombineGeoDF(self, GDF_Phase_1):
        try:
            buffer_distance = 50
            combined_gdf_buffered = GDF_Phase_1.copy()
            combined_gdf_buffered['geometry'] = combined_gdf_buffered.geometry.buffer(buffer_distance)
            combined_gdf_buffered['resultsGDF_index'] = combined_gdf_buffered.index

            gdf_roads_buffered = self.Roads.copy()
            gdf_roads_buffered = gdf_roads_buffered.drop(["اسم_الطريق"], axis=1)
            gdf_roads_buffered = gdf_roads_buffered.dropna()
            gdf_roads_buffered['geometry'] = gdf_roads_buffered.geometry.buffer(buffer_distance)

            columns_to_keep = ['حالة_الرصف', 'عرض_الطريق']
            merged_gdf = gpd.sjoin(
                combined_gdf_buffered,
                gdf_roads_buffered[columns_to_keep + ['geometry']],
                how='inner',
                predicate='intersects'
            )
            merged_gdf.reset_index(drop=True, inplace=True)

            for i, row in merged_gdf.iterrows():
                merged_gdf.loc[i, "geometry"] = GDF_Phase_1.loc[row["resultsGDF_index"], "geometry"]

            return merged_gdf
        except Exception as e:
            print(f"CombineGeoDF error: {e}")
            return None

def generate_map(data, style_function=None):
    try:
        m = folium.Map(zoom_start=12)
        if style_function is None:
            style_function = lambda x: {
                'fillColor': 'red',
                'color': 'blue',
                'weight': 6,
                'opacity': 1,
                'fillOpacity': 0.5
            }

        gdf_filtered = data[data.geometry.notnull()]
        for _, row in gdf_filtered.iterrows():
            folium.GeoJson(
                row['geometry'],
                style_function=style_function
            ).add_to(m)
        return m
    except Exception as e:
        print(f"Map generation error: {e}")
        return None

def parse_indexes(response_str):
    try:
        # First try to find a list pattern in the response
        list_pattern = r'\[([\d\s,]+)\]'
        match = re.search(list_pattern, str(response_str))
        
        if match:
            # Clean and parse the matched list
            cleaned = match.group(0)
            indexes = ast.literal_eval(cleaned)
            if isinstance(indexes, list):
                return [int(i) for i in indexes if isinstance(i, (int, str)) and str(i).isdigit()]
        
        # If no list found, try to extract numbers
        numbers = re.findall(r'\d+', str(response_str))
        if numbers:
            return [int(n) for n in numbers]
        
        return []
    except Exception as e:
        print(f"Error parsing indexes: {e}")
        return []

def filter_houses(gdf, user_query):
    try:
        llm_agent = ChatGroq(
            temperature=0.2,
            model_name="mixtral-8x7b-32768"
        )
        agent = create_pandas_dataframe_agent(
            llm_agent,
            gdf,
            verbose=True,
            allow_dangerous_code=True,
            handle_parsing_errors=True
        )
        filter_prompt = f"""
        Analyze the dataset and return a list of indexes for properties that match: {user_query}
        Important instructions:
        1. Return ONLY a list of indexes in this format: [1, 2, 3]
        2. Return at least 5 indexes if possible
        3. If no exact matches, return similar properties
        4. Do not include any explanation or text
        5. Ensure indexes are within the valid range of the dataset
        """
        response = agent.run(filter_prompt)
        indexes = parse_indexes(response)
        
        # Validate indexes against dataframe size
        valid_indexes = [i for i in indexes if i < len(gdf)]
        
        # If no valid indexes found, return first 5 rows
        if not valid_indexes:
            return list(range(min(5, len(gdf))))
            
        return valid_indexes
    except Exception as e:
        print(f"Filter houses error: {e}")
        return list(range(min(5, len(gdf))))  # Fallback to first 5 rows

@app.route("/", methods=["GET", "POST"])
def index():
    global user_messages, llm_responses
    
    if request.method == "POST":
        try:
            user_input = request.form.get("user_input", "")
            model_choice = request.form.get("model_choice", "default")
            
            if user_input:
                user_messages.append(user_input)
            
            try:
                gdf_file = gpd.read_file("combined_gdf.gpkg")
                roads_file = gpd.read_file('طرق.gdb.zip')
                gdf_file = gdf_file.drop(["index_right", "Shape_Length_right", "Shape_Length_left", "Shape_Area_right"], axis=1)
            except Exception as e:
                print(f"Error loading files: {e}")
                return "Error loading geodata files", 500

            try:
                if model_choice == "custom":
                    indexes = filter_houses(gdf_file, user_input)
                    # Always show something, even if no exact matches
                    folium_map = generate_map(gdf_file.iloc[indexes])
                    if not indexes:
                        print("No exact matches found, showing default properties")
                else:
                    rec = Recommender(chain_ForExtract_Reco)
                    rec_Roads = Recommender(chain_ForExtract_Roads)
                    agent = Agent(rec, rec_Roads, roads_file, gdf_file)
                    resultsGDF = agent.invoke(user_input)
                    if resultsGDF is None or resultsGDF.empty:
                        # Fallback to showing first 5 properties
                        resultsGDF = gdf_file.iloc[:5]
                    folium_map = generate_map(resultsGDF)

                if not folium_map:
                    return "Error generating map", 500

                llm_response = llm.invoke(f"User input: {user_input} - Your task is only to provide a human-like response assume the map generated already dont say any information or numbers or facts.")
                llm_responses.append(llm_response.content if hasattr(llm_response, 'content') else str(llm_response))
                
                return render_template(
                    "index.html",
                    map_html=folium_map._repr_html_(),
                    uploaded_file_name=request.files["gdp_file"].filename if "gdp_file" in request.files else None,
                    user_messages=user_messages,
                    llm_responses=llm_responses
                )
            except Exception as e:
                print(f"Processing error: {e}")
                return f"Error processing request: {str(e)}", 500

        except Exception as e:
            print(f"Route error: {e}")
            return f"An error occurred: {str(e)}", 500

    return render_template("index.html", map_html=None, uploaded_file_name=None, user_messages=[], llm_responses=[])

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
