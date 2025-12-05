# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import date
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# # For model training
# from sklearn.metrics import mean_squared_error
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import train_test_split

# load_dotenv()  # This loads any variables (like OPENAI_API_KEY) from your .env

# CHAT_GPT_MODEL_VERSION = "gpt-4o" #"gpt-3.5-turbo" # "gpt-4o"  "gpt-4o-mini"

# VS_WEATHER_BASE_URL = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/"
# VC_WEATHER_API_KEY = "YOUR_WEATHER_API_KEY_HERE"

# # Create SSL context using certifi's trusted certificates
# ssl_context = ssl.create_default_context(cafile=certifi.where())

# # Retrieve your OpenAI API key
# # openai.api_key = os.getenv("OPENAI_API_KEY")
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")
# # client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()

# # Allow cross-origin requests from anywhere (or specify your frontend domain)
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],  # e.g. ["http://localhost:3000"] if you want to be strict or ["*"] for any
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner", "riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user", "bots": ["demandPlanner", "riskManagement", "inventoryManagement"]},
# }

# # --------------- Data Loading & Model Training ---------------
# print("Loading CSV and training models...")

# # 1) Read your CSV (with weather data, etc.)
# df = pd.read_csv("data.csv")  # Make sure "data.csv" is in the same folder or adjust path

# # 2) Convert ACTUALDELIVERYDATE to datetime
# #    If your file uses MM/DD/YYYY:
# df["ACTUALDELIVERYDATE"] = pd.to_datetime(df["ACTUALDELIVERYDATE"], format="%m/%d/%Y", errors="coerce")

# # 3) Create year/month columns
# df["year"] = df["ACTUALDELIVERYDATE"].dt.year.astype(np.int64)
# df["month"] = df["ACTUALDELIVERYDATE"].dt.month.astype(np.int64)

# # 4) One‐hot encode city & conditions if desired
# df = pd.get_dummies(df, columns=["conditions"], drop_first=False)

# # 5) Separate features vs. target
# #    We’ll use SHIPPEDQUANTITY as the target
# X = df.drop(["SHIPPEDQUANTITY", "ACTUALDELIVERYDATE", "CITY"], axis=1, errors="ignore")
# y = df["SHIPPEDQUANTITY"]

# # 6) Train‐test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # 7) Train Random Forest
# rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
# rf_reg.fit(X_train, y_train)
# y_pred_rf = rf_reg.predict(X_test)
# mse_rf = mean_squared_error(y_test, y_pred_rf)
# print("RandomForest MSE:", mse_rf)

# # 8) Train XGBoost
# xgb_reg = xgb.XGBRegressor(
#     objective="reg:squarederror", n_estimators=100, learning_rate=0.1
# )
# xgb_reg.fit(X_train, y_train)
# print(X_test)
# y_pred_xgb = xgb_reg.predict(X_test)
# mse_xgb = mean_squared_error(y_test, y_pred_xgb)
# print("XGBoost MSE:", mse_xgb)

# # 9) Generate json representation as dataframe for openAi usage
# df_json = df.head(100).to_json(orient="records")

# print("Models trained. Ready to serve requests.\n")

# # --------------- Utility Classes & Functions ---------------

# class ChatMessage(BaseModel):
#     """Single message in the conversation."""
#     role: str      # "user" or "assistant"
#     content: str

# class ChatPayload(BaseModel):
#     """Payload from the frontend, containing the entire conversation."""
#     messages: List[ChatMessage]

# def correlation_with_weather(df: pd.DataFrame) -> str:
#     """
#     Example: compute correlation between SHIPPEDQUANTITY and some weather columns (temp, humidity, etc.)
#     Then return a small text summary for OpenAI to incorporate.
#     Adjust or expand as needed for your actual logic.
#     """
#     weather_cols = ["tempmax", "tempmin", "temp", "dew", "humidity", "precip", "snow", "windspeed", "pressure", "uvindex"]
#     existing = [c for c in weather_cols if c in df.columns]
#     if not existing:
#         return "No recognized weather columns to compute correlation."

#     corr_values = df[["SHIPPEDQUANTITY"] + existing].corr()["SHIPPEDQUANTITY"].drop("SHIPPEDQUANTITY")
#     # e.g. series like: tempmax -> 0.25, humidity -> -0.45, ...
#     msg = "Correlation of SHIPPEDQUANTITY with weather columns:\n\n"
#     for col, val in corr_values.items():
#         msg += f"  - {col}: {val:.3f}\n"
#     return msg

# def ask_openai_with_dataset_included(system_instructions: str, user_content: str) -> str:
#     """
#     Helper to call OpenAI's ChatCompletion (gpt-3.5-turbo).
#     We pass a system prompt plus user text, and return the assistant's string reply.
#     """
#     response = client.chat.completions.create(
#         model=CHAT_GPT_MODEL_VERSION,
#         messages=[
#             {"role": "system", "content": system_instructions},
#             {"role": "system", "content": f"data: \n{df_json}"},
#             {"role": "user", "content": user_content}
#         ],
#         temperature=0.4,
#         max_tokens=300
#     )

#     return response.choices[0].message.content

# def ask_openai_general(instruction: str, content: str):
#     try:
#         gpt_messages = [
#             { "role": "system", "content": instruction },
#             { "role": "user", "content": content }
#         ]

#         # Call GPT-4 Vision via the custom client
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=gpt_messages,
#             # response_format=TopicResponse,
#             temperature=0,
#             # max_tokens=300
#         )

#         print(response)

#         # Extract the response from GPT-4 Vision and return it
#         return response.choices[0].message.content
#     except Exception as e:
#         print(e)
#         raise HTTPException(status_code=500, detail=str(e))

# INSTRUCTION_TO_DEFINE_QUESTION_TYPE = """You are a helpful analyzer. please analyze this text to understand what is the type of ask needed.
#             please give me the response as one of the following(forecast, weather prediction, prediction depends on weather, weather info, historical, draw, graph, chart, general, dataset related)
#             send the response as dictionary key and value format with field 'result'
#             """

# INSTRUCTION_FOR_FORECAST_TYPE = """You are a helpful assistant that extracts parameters from text.
#             please analyze bellow text to find the values for (['product', 'location', 'LATITUDE', 'LONGITUDE', 'temperature max', 'temperature min', 'temperature', 'dew', 'humidity', 'snow', 'wind speed', 'pressure', 'year', 'month'])
#             alse let me know if it is mentioned that the weather 'is clear?', 'is partially cloudy?', 'is rain?', 'is snow?'.
#             please add in the response field called 'result' with value "WEATHER_INFO" if user asking for weather information or "FORECAST" if user asking for forecasting or "HISTORY" if user asking for history other wise "NON"
#             send the parameters on dictionary key and value format
#             """

# location_latitudes = {1015: 39.103119, 
#                       1016: 40.191891, 
#                       1126: 35.393528}
 
# location_longitudes = {1015: -84.512016, 
#                        1016: -85.401695, 
#                        1126: -119.043732}

# def parse_openai_response_to_json(response: str):
#     response = response.replace("'", '"')
#     response = response.replace("\n", '')
#     response = response.replace("None", '""')
#     response = response.replace("null", '""')
#     response = response.replace("```json", '')
#     response = response.replace("```", '')
#     response = response.strip()
#     response = response[1:-1] if response.startswith('"') else response
#     response = response[1:-1] if response.startswith("'") else response

#     return json.loads(response)

# def handle_send_request_to_openai(system_prompt, message, include_dataset: bool=False):
#     # We'll pass the entire user’s message as is
#     user_content = "USER says: " + message
#     raw_assistantReply = ask_openai_with_dataset_included(system_prompt, user_content) if include_dataset else ask_openai_general(system_prompt, user_content)

#     return remove_code_blocks_from_openai_chart_response(raw_assistantReply)

# def convert_month(month: str):
#     lower_month = month.lower()
#     if lower_month == 'january':
#         return 1
#     elif lower_month == 'february':
#         return 2
#     elif lower_month == 'march':
#         return 3
#     elif lower_month == 'april':
#         return 4
#     elif lower_month == 'may':
#         return 5
#     elif lower_month == 'june':
#         return 6
#     elif lower_month == 'july':
#         return 7
#     elif lower_month == 'august':
#         return 8
#     elif lower_month == 'september':
#         return 9
#     elif lower_month == 'october':
#         return 10
#     elif lower_month == 'november':
#         return 11
#     elif lower_month == 'december':
#         return 12
#     elif lower_month == 'previous month':
#         return 12
#     elif lower_month == 'current month':
#         return 1
#     elif lower_month == 'next month':
#         return 2
#     else:
#         return 0

# def convert_product(param: str):
#     if param == 'Product 1':
#         return [ 3000003 ]
#     elif param.isnumeric():
#         return [ int(param) ]
#     else:
#         return df['PRODID'].unique()

# def convert_location(param: str):
#     if param == 'Texas':
#         return [ 1126 ]
#     elif param.isnumeric():
#         return [ int(param) ]
#     else:
#         return df['LOCID'].unique()

# def convert_boolean_param(param) -> bool:
#     if(not param):
#        return False
#     if isinstance(param, bool):
#         return param
#     elif isinstance(param, numbers.Number):
#         if param == 0:
#             return False
#         else:
#             return True
#     elif isinstance(param, str) and any(key in param.lower() for key in ['1', 'true', 'yes', 'all']):
#         return True
#     else:
#         return False

# def convert_boolean_wether_condition(param, keys) -> bool:
#     if(not param):
#        return False
#     elif isinstance(param, str) and any(key in param.lower() for key in keys):
#         return True
#     else:
#         return False

# def get_param(data, name, default = 0):
#     return default if name not in data or not data[name] or data[name] == "" else data[name]

# def prepare_xgboost_forecast_request(data):
#     year = int(get_param(data=data, name="year"))
#     month = convert_month(get_param(data=data, name="month", default="0"))

#     products = convert_product(get_param(data=data, name="product", default=""))
#     locations = convert_location(get_param(data=data, name="location", default=""))

#     locations_weather = {}
#     for loc in locations:
#         latitude = location_latitudes.get(loc)
#         longitude = location_longitudes.get(loc)

#         weather_data = call_visual_crossing_weather_api(latitude=latitude, longitude=longitude, date=date(year, month, 15))["days"][0]

#         weather_data["LATITUDE"] = latitude
#         weather_data["LONGITUDE"] = longitude

#         weather_data["isRain"] = convert_boolean_wether_condition(param = get_param(data=weather_data, name="conditions", default=False), keys=['rain'])
#         weather_data["isSnow"] = convert_boolean_wether_condition(param = get_param(data=weather_data, name="conditions", default=False), keys=['snow'])
#         weather_data["isClear"] = convert_boolean_wether_condition(param = get_param(data=weather_data, name="conditions", default=False), keys=['clear'])
#         weather_data["isCloudy"] = convert_boolean_wether_condition(param = get_param(data=weather_data, name="conditions", default=False), keys=['cloud'])
#         weather_data["isOvercast"] = convert_boolean_wether_condition(param = get_param(data=weather_data, name="conditions", default=False), keys=['overcast'])

#         locations_weather[loc] = weather_data

#     forecast_request = {
#         'LOCID': [], 'PRODID': [], 'LATITUDE': [], 'LONGITUDE': [], 'tempmax': [], 'tempmin': [], 'temp': [], 'dew': [],
#         'humidity': [], 'precip': [], 'snow': [], 'windspeed': [], 'pressure': [], 'uvindex': [], 'severerisk': [], 'year': [],
#         'month': [], 'conditions_Clear': [], 'conditions_Overcast': [], 'conditions_Partially cloudy': [], 'conditions_Rain': [],
#         'conditions_Rain, Overcast': [], 'conditions_Rain, Partially cloudy': [], 'conditions_Snow, Partially cloudy': [],
#         'conditions_Snow, Rain, Overcast': [], 'conditions_Snow, Rain, Partially cloudy': []
#     }

#     for loc in locations:
#         for prod in products:
#             data_with_weather = locations_weather[loc]

#             isRain = get_param(data=data_with_weather, name="isRain")
#             isSnow = get_param(data=data_with_weather, name="isSnow")
#             isClear = get_param(data=data_with_weather, name="isClear")
#             isCloudy = get_param(data=data_with_weather, name="isCloudy")
#             isOvercast = get_param(data=data_with_weather, name="isOvercast")

#             forecast_request["LOCID"].append(loc)
#             forecast_request["PRODID"].append(prod)
#             forecast_request["LATITUDE"].append(get_param(data=data_with_weather, name="LATITUDE"))
#             forecast_request["LONGITUDE"].append(get_param(data=data_with_weather, name="LONGITUDE"))
#             forecast_request["tempmax"].append(get_param(data=data_with_weather, name="tempmax"))
#             forecast_request["tempmin"].append(get_param(data=data_with_weather, name="tempmin"))
#             forecast_request["temp"].append(get_param(data=data_with_weather, name="temp"))
#             forecast_request["dew"].append(get_param(data=data_with_weather, name="dew"))
#             forecast_request["humidity"].append(get_param(data=data_with_weather, name="humidity"))
#             forecast_request["precip"].append(get_param(data=data_with_weather, name="precip"))
#             forecast_request["snow"].append(get_param(data=data_with_weather, name="snow"))
#             forecast_request["windspeed"].append(get_param(data=data_with_weather, name="windspeed"))
#             forecast_request["pressure"].append(get_param(data=data_with_weather, name="pressure"))
#             forecast_request["uvindex"].append(get_param(data=data_with_weather, name="uvindex"))
#             forecast_request["severerisk"].append(0)
#             forecast_request["year"].append(year)
#             forecast_request["month"].append(month)
#             forecast_request["conditions_Clear"].append(isClear)
#             forecast_request["conditions_Overcast"].append(isOvercast)
#             forecast_request["conditions_Partially cloudy"].append(isCloudy)
#             forecast_request["conditions_Rain"].append(isRain)
#             forecast_request["conditions_Rain, Overcast"].append(isRain and isOvercast)
#             forecast_request["conditions_Rain, Partially cloudy"].append(isRain and isCloudy)
#             forecast_request["conditions_Snow, Partially cloudy"].append(isSnow and isCloudy)
#             forecast_request["conditions_Snow, Rain, Overcast"].append(isSnow and isRain and isOvercast)
#             forecast_request["conditions_Snow, Rain, Partially cloudy"].append(isSnow and isRain and isCloudy)
    
#     return {"forecast_request": forecast_request, "weather_data": locations_weather}

# def remove_code_blocks_from_openai_chart_response(text: str):
#   new_test = re.sub(r"```([\s\S]*?)```", '', text)
#   return new_test

# def parse_openai_response_to_generate_chart_request(reply_text):
#     # Example:
#     # CHART_REQUEST: chartType=line, xAxis=month, yAxis=ShippedQuantity
#     # or: CHART_REQUEST: chartType=pie, xAxis=product, yAxis=sales
#     regex = r'CHART_REQUEST:\s*chartType=([^,]+),\s*xAxis=([^,]+),\s*yAxis=([^\s]+)'
#     match = re.search(regex, reply_text, re.IGNORECASE)
#     if not match:
#         return None

#     chart_type = match.group(1).strip()
#     x_axis = match.group(2).strip()
#     y_axis = match.group(3).strip()

#     return {'chartType': chart_type, 'xAxis': x_axis, 'yAxis': y_axis}

# def call_visual_crossing_weather_api(latitude, longitude, date):
#     query_url = str( VS_WEATHER_BASE_URL
#                     + str(latitude) + "%2C%20" + str(longitude) + "/" + str(date)
#                     + "?unitGroup=us&elements=tempmax%2Ctempmin%2Ctemp%2Cdew%2Chumidity%2Cprecip%2Csnow%2Cwindspeed%2Cpressure%2Cuvindex%2Csevererisk%2Cconditions"
#                     + "&include=days%2Cremote%2Cobs%2Cfcst&key=" + VC_WEATHER_API_KEY + "&contentType=json")

#     try:
#         response = requests.get(query_url)
#         response.raise_for_status()  # Raise HTTPError for bad responses (4xx or 5xx)
#         weather_data = response.json()
#         return weather_data

#     except urllib.error.HTTPError  as e:
#         error_info = e.read().decode() 
#         print('Error code: ', e.code, error_info)
#         raise HTTPException(status_code=500, detail=str(e))
        
#     except urllib.error.URLError as e: 
#         print('Error code: ', e.reason)
#         raise HTTPException(status_code=500, detail=str(e))

# # --------------- Main Inference Logic ---------------

# # Login endpoint
# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     username = form_data.username
#     password = form_data.password
    
#     if username not in USERS or USERS[username]["password"] != password:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
    
#     # Store session in cookies
#     response = JSONResponse(content={"message": "Login successful", "user": USERS[username]})
#     response.set_cookie(key="session", value=username, httponly=True)
#     return response

# # Logout endpoint
# @app.post("/logout")
# async def logout():
#     response = JSONResponse(content={"message": "Logged out successfully"})
#     response.delete_cookie("session")
#     return response

# # Protected user route
# @app.get("/user")
# async def get_user(request: Request):
#     session = request.cookies.get("session")
    
#     if not session or session not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
    
#     return {"username": session}

# @app.post("/upload")
# async def upload(file: UploadFile = File(...)):
#     """
#     Upload a CSV file and process its contents.
#     """

#     # Read the file contents
#     contents = await file.read()

#     # Decode the bytes into a string
#     decoded_contents = contents.decode("utf-8")

#     # Create a pandas DataFrame from the CSV data
#     df = pd.read_csv(StringIO(decoded_contents))

#     return {"filename": file.filename, "message": "File uploaded successfully!"}

# # @app.route('/generate_chart', methods=['POST'])
# def generate_chart(req_json):
#     """
#     Generates a matplotlib chart (bar, line, or pie) from the dataset
#     for the requested xAxis and yAxis columns.
#     Returns a base64-encoded PNG image.
#     """
#     global df
#     if df is None:
#         return jsonify({"error": "No dataframe available. Please upload CSV first."}), 400

#     # req_json = request.get_json()
#     chart_type = req_json.get('chartType', 'bar').lower()
#     x_col = req_json.get('xAxis')
#     y_col = req_json.get('yAxis')

#     if not x_col or not y_col:
#         return jsonify({"error": "Must provide xAxis and yAxis in request JSON"}), 400
#     if x_col not in df.columns or y_col not in df.columns:
#         return jsonify({"error": f"Invalid columns: {x_col}, {y_col}"}), 400

#     # Build a simple plot
#     fig, ax = plt.subplots(figsize=(6,4))

#     # Group by x_col and sum y_col for demonstration
#     grouped = df.groupby(x_col)[y_col].sum().reset_index()

#     if chart_type == 'line':
#         ax.plot(grouped[x_col], grouped[y_col], marker='o')
#         ax.set_title(f"Line Chart: {x_col} vs {y_col}")
#         ax.set_xlabel(x_col)
#         ax.set_ylabel(y_col)
#     elif chart_type == 'pie':
#         # For a pie chart, x_col are categories, y_col are numeric
#         labels = grouped[x_col].astype(str) # ensure strings
#         sizes = grouped[y_col].values
#         ax.pie(sizes, labels=labels, autopct='%1.1f%%')
#         ax.set_title(f"Pie Chart of {y_col} by {x_col}")
#     else:
#         # default to bar
#         ax.bar(grouped[x_col], grouped[y_col])
#         ax.set_title(f"Bar Chart: {x_col} vs {y_col}")
#         ax.set_xlabel(x_col)
#         ax.set_ylabel(y_col)

#     # Convert to base64
#     pngImage = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(pngImage, format="png")
#     pngImage.seek(0)
#     encoded = base64.b64encode(pngImage.getvalue()).decode('utf-8')
#     plt.close(fig)

#     return {"imageBase64": encoded}#jsonify({"chart_base64": encoded})

# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     """
#     The frontend sends the entire conversation. We check the last user message:
#       - If it mentions 'forecast' or 'predict' or 'next months', do ML prediction.
#       - If it mentions 'historical' or 'past' or specific date references, do a CSV lookup.
#       - If it mentions 'weather' or 'correlation', compute correlations.
#       - Otherwise, just pass everything to OpenAI for a normal conversation.

#     Then we combine the numeric results or correlation text with an OpenAI call
#     so the final response is natural language.
#     """
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_message = payload.messages[-1].content

#     response = ask_openai_general(instruction=INSTRUCTION_TO_DEFINE_QUESTION_TYPE, content=last_message)
#     json_response = parse_openai_response_to_json(response=response)
#     result = json_response['result'] if json_response.get("result") is not None else "general"
#     result = result.lower()

#     if(result in ["chart", "draw", "graph"]):
#         return handle_chart_request(last_message)
#     elif(result in ["forecast"]):
#         return handle_xgboost_request(last_message)
#     elif(result in ["dataset related"]):
#         return handle_dataset_request(last_message)
#     else:
#         return handle_general_request(last_message)

# def handle_xgboost_request(message):
#     prompt = f"""
#         Text: "{message}"
#         """

#     response = ask_openai_general(instruction=INSTRUCTION_FOR_FORECAST_TYPE, content=prompt)
#     json_response = parse_openai_response_to_json(response=response)
#     result = json_response['result'] if json_response.get("result") is not None else "general"
#     result = result.lower()

#     if result == "weather_info" or result == "forecast":
#         prepared_request = prepare_xgboost_forecast_request(json_response)
#         data = pd.DataFrame(prepared_request["forecast_request"])

#         y_pred_xgb = xgb_reg.predict(data)
#         print(y_pred_xgb)

#         productArray = data['PRODID'].values
#         locationArray = data['LOCID'].values
#         data = {'Product': productArray, 'Location': locationArray, 'Demand': y_pred_xgb}
#         pdr = pd.DataFrame(data)

#         weather_data_keys = ["LATITUDE", "LONGITUDE", "tempmax", "tempmin", "temp", "dew", "humidity", "precip", "windspeed", "pressure", "conditions"]
#         weather_data_from_api = prepared_request["weather_data"]
#         weather_data_array = np.array([])

#         for loc in weather_data_from_api:
#             weather_data_array = np.append(weather_data_array, "-")
#             weather_data_array = np.append(weather_data_array, "Weather data for location: " + str(loc))
#             for weather_param in weather_data_keys:
#                 weather_data_array = np.append(weather_data_array, weather_param + ": " + str(weather_data_from_api[loc][weather_param]))

#         weather_data = {'These predictions were based  on the following weather variables:': weather_data_array}
#         pdr_weather = pd.DataFrame(weather_data)

#         assistant_reply = pdr.to_string(index=False)
#         assistant_reply += "\n\n" + pdr_weather.to_string(index=False)

#         return {"assistant_message": assistant_reply}
#     else:
#         return handle_general_request(message)

# def handle_chart_request(message):
#     system_prompt = f"""You are a helpful data assistant. The CSV has been uploaded and stored on the backend 
#             with Columns: {', '.join(df.columns.tolist())}
#             We can train or predict future demand with random forest or xgboost. 
#             We can also show the training and testing sets, or retrain if a new file is uploaded.
#             We can also generate bar/line/pie charts if the user requests them using this format:
#             "CHART_REQUEST: chartType=bar (or line/pie), xAxis=..., yAxis=..."
#             If the user wants to see train/test sets, that can be shown from the /show_train_test endpoint.
#             Remember: do NOT provide any code blocks or JSON in your response."""
    
#     assistant_reply = handle_send_request_to_openai(system_prompt=system_prompt, message=message, include_dataset=True)

#     chart_request = parse_openai_response_to_generate_chart_request(assistant_reply)

#     if chart_request:
#         try:
#             chart = generate_chart(chart_request)
#         except Exception as e:
#             print(e)
#             raise HTTPException(status_code=500, detail=str(e))
    
#     return {"assistant_message": assistant_reply, "new_graph": chart} if 'chart' in locals() else {"assistant_message": assistant_reply}

# def handle_general_request(message):
#     system_prompt = ("You are a helpful assistant for please help answering user question")

#     assistant_reply = handle_send_request_to_openai(system_prompt=system_prompt, message=message)

#     return {"assistant_message": assistant_reply}

# def handle_dataset_request(message):
#     system_prompt = ("""You are a helpful assistant for demand forecasting.
#                     You have access to historical shipping data and trained ML models. 
#                     You can see the user conversation, plus the 'result' from the system if we do any calculations. 
#                     Combine them to give a helpful, natural-sounding reply. 
#                     If the user is asking to see how demand is impacted by weather, you might use correlation info, etc. 
#                     If the user wants a forecast, use the ML predictions we provide. If they want historical info, use the CSV lookup. 
#                     If you only have partial data, politely mention any limitations.
#                     """
#         )
    
#     assistant_reply = handle_send_request_to_openai(system_prompt=system_prompt, message=message, include_dataset=True)

#     return {"assistant_message": assistant_reply}

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)



# Version 5
# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request
# import io
# import warnings

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import datetime, timedelta
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# warnings.filterwarnings("ignore")

# load_dotenv()

# CHAT_GPT_MODEL_VERSION = "gpt-4o"

# # Insert your real or test key here
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner", "riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user", "bots": ["demandPlanner", "riskManagement", "inventoryManagement"]},
# }


# # ============ 1) Data Loading / Feature Engineering / Model Training ============

# def create_features(df, lags=4, rolling_window=3):
#     """Create additional columns (Resistance, Conductance, lags, rolling stats) for each transformer."""
#     df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
#     df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

#     df = df.sort_values(by=["Timestamp", "TransformerID"])
#     df["Timestamp"] = pd.to_datetime(df["Timestamp"])

#     # Basic time-based features
#     df["Year"] = df["Timestamp"].dt.year
#     df["Month"] = df["Timestamp"].dt.month
#     df["Day"] = df["Timestamp"].dt.day
#     df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

#     # Lag features
#     for lag in range(1, lags + 1):
#         for col in ["Voltage", "Current", "Power", 
#                     "Resistance", "Conductance", 
#                     "Temperature", "LoadPercentage", "OilLevel"]:
#             df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

#     # Rolling mean/std
#     for col in ["Voltage", "Current", "Power", 
#                 "Resistance", "Conductance", 
#                 "Temperature", "LoadPercentage", "OilLevel"]:
#         df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).mean()
#         )
#         df[f"{col}_rolling_std"] = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).std()
#         )

#     df = df.dropna().reset_index(drop=True)
#     return df

# def preprocess_data(df):
#     """Encode 'Event' as the classification target, and do a time-based 80/20 split."""
#     from sklearn.preprocessing import LabelEncoder

#     label_encoder_event = LabelEncoder()
#     df["EventEncoded"] = label_encoder_event.fit_transform(df["Event"])

#     features = [
#         c for c in df.columns
#         if ("_lag" in c or "_rolling" in c or c in ["Year", "Month", "Day", "DayOfWeek"])
#     ]
#     target = "EventEncoded"

#     train_size = int(len(df) * 0.8)
#     X_train = df[features].iloc[:train_size]
#     y_train = df[target].iloc[:train_size]
#     X_test  = df[features].iloc[train_size:]
#     y_test  = df[target].iloc[train_size:]

#     return X_train, X_test, y_train, y_test, label_encoder_event, features

# def train_xgboost_model(X_train, y_train, X_test, y_test):
#     xgb_model = xgb.XGBClassifier(
#         objective="multi:softmax",
#         eval_metric="mlogloss",
#         use_label_encoder=False,
#         max_depth=None,
#         n_estimators=100,
#         learning_rate=0.3,
#         subsample=1,
#         gamma=0,
#         min_child_weight=1,
#         colsample_bytree=0.9,
#         random_state=42
#     )
#     xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
#     return xgb_model

# def predict_event(transformer_id, timestamp, df, model, label_encoder_event, features, lags=4):
#     """Predict 'Event' for a single (TransformerID, future date)."""
#     timestamp = pd.to_datetime(timestamp)
#     # get the last 'lags' rows for that transformer
#     recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
#     if recent_data.empty or len(recent_data) < lags:
#         return "Insufficient data"

#     # build the input row
#     row = {
#         "Year": timestamp.year,
#         "Month": timestamp.month,
#         "Day": timestamp.day,
#         "DayOfWeek": timestamp.weekday()
#     }
#     for lag in range(1, lags + 1):
#         for col in ["Voltage","Current","Power","Resistance","Conductance",
#                     "Temperature","LoadPercentage","OilLevel"]:
#             row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

#     for col in ["Voltage","Current","Power","Resistance","Conductance",
#                 "Temperature","LoadPercentage","OilLevel"]:
#         row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
#         row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

#     input_df = pd.DataFrame([row])
#     # ensure columns match
#     for needed_col in features:
#         if needed_col not in input_df.columns:
#             input_df[needed_col] = 0.0

#     input_df = input_df[features]
#     pred_code = model.predict(input_df)[0]
#     return label_encoder_event.inverse_transform([pred_code])[0]

# def generate_one_month_predictions(df, model, label_encoder_event, features):
#     """
#     We'll find the last date in the dataset and generate daily predictions 
#     for ~30 days after that for each transformer.
#     """
#     future_rows = []
#     t_ids = df["TransformerID"].unique()

#     df_sorted = df.sort_values("Timestamp")
#     last_date_in_data = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])  # final date
#     n_days = 30

#     for t in t_ids:
#         for offset in range(1, n_days+1):
#             future_date = last_date_in_data + timedelta(days=offset)
#             result = predict_event(
#                 transformer_id=t,
#                 timestamp=future_date,
#                 df=df,
#                 model=model,
#                 label_encoder_event=label_encoder_event,
#                 features=features,
#                 lags=4
#             )
#             future_rows.append({
#                 "TransformerID": t,
#                 "Timestamp": str(future_date.date()),
#                 "PredictedEvent": result
#             })
#     return pd.DataFrame(future_rows)


# # ============ Load Data, Build Model, Prepare Predictions ============

# df_enu = pd.read_csv("Expanded_TransformersEventData.csv")
# df_enu = create_features(df_enu, lags=4, rolling_window=3)
# X_train, X_test, y_train, y_test, le_event, feat_cols = preprocess_data(df_enu)
# xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

# # Keep the historical data in memory
# historical_df = df_enu.copy()

# # Create a small future DataFrame: ~30 days after the last date
# predictions_df = generate_one_month_predictions(
#     df=historical_df, 
#     model=xgb_model, 
#     label_encoder_event=le_event, 
#     features=feat_cols
# )

# # ============ 2) Utility: Simple Python Parsers for user query ============

# def parse_transformer_id(message: str) -> str:
#     """Look for 'TX-xxxx' patterns in the user's text using regex."""
#     pattern = r"(TX-\d{4})"
#     match = re.search(pattern, message.upper())
#     if match:
#         return match.group(1).upper()
#     return ""

# def parse_date_from_text(message: str) -> datetime or None:
#     """Try to find day/month/year in user's text with a simple approach."""
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }

#     all_nums = re.findall(r"\d+", message)
#     possible_month = None
#     for mm in months_map.keys():
#         if mm in message.upper():
#             possible_month = mm
#             break

#     day_candidate = None
#     year_candidate = None

#     for num in all_nums:
#         val = int(num)
#         if 1 <= val <= 31 and day_candidate is None:
#             day_candidate = val
#         if 1900 <= val <= 2100 and year_candidate is None:
#             year_candidate = val

#     if day_candidate and possible_month and year_candidate:
#         month_num = months_map[possible_month]
#         try:
#             return datetime(year_candidate, month_num, day_candidate)
#         except:
#             return None

#     # fallback if user typed 2025-01-20
#     pattern_iso = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
#     match_iso = re.search(pattern_iso, message)
#     if match_iso:
#         y = int(match_iso.group(1))
#         m = int(match_iso.group(2))
#         d = int(match_iso.group(3))
#         try:
#             return datetime(y, m, d)
#         except:
#             return None

#     return None


# def parse_month_year_from_text(message: str):
#     """
#     For charts: we might want to parse something like 'January 2025' or 'March 2026'.
#     We'll return (month, year). If not found, return (None, None).
#     """
#     # Very similar approach:
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     possible_month = None
#     for mm in months_map.keys():
#         if mm in message.upper():
#             possible_month = mm
#             break
#     year_candidate = None
#     all_nums = re.findall(r"\d+", message)
#     for num in all_nums:
#         val = int(num)
#         if 1900 <= val <= 2100:
#             year_candidate = val
#             break

#     if possible_month and year_candidate:
#         return (months_map[possible_month], year_candidate)
#     else:
#         return (None, None)

# # ============ 3) The Chat Endpoints / GPT Helpers ============

# def ask_openai_general(instruction: str, content: str):
#     """Call GPT for general questions."""
#     try:
#         gpt_messages = [
#             {"role": "system", "content": instruction},
#             {"role": "user", "content": content}
#         ]
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=gpt_messages,
#             temperature=0
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatPayload(BaseModel):
#     messages: List[ChatMessage]

# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     username = form_data.username
#     password = form_data.password
#     if username not in USERS or USERS[username]["password"] != password:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
#     response = JSONResponse(content={"message": "Login successful", "user": USERS[username]})
#     response.set_cookie(key="session", value=username, httponly=True)
#     return response

# @app.post("/logout")
# async def logout():
#     response = JSONResponse(content={"message": "Logged out successfully"})
#     response.delete_cookie("session")
#     return response

# @app.get("/user")
# async def get_user(request: Request):
#     session = request.cookies.get("session")
#     if not session or session not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
#     return {"username": session}

# @app.post("/upload")
# async def upload(file: UploadFile = File(...)):
#     """If you want to retrain with a new CSV, do so here if needed."""
#     contents = await file.read()
#     decoded = contents.decode("utf-8")
#     _df_temp = pd.read_csv(StringIO(decoded))
#     # Potentially re-train here
#     return {"filename": file.filename, "message": "File uploaded successfully!"}

# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     """
#     The main endpoint the frontend calls with the entire conversation.
#     We check if user wants forecast, historical, chart, or general request.
#     """
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_user_message = payload.messages[-1].content.lower()

#     if any(w in last_user_message for w in ["chart", "histogram", "bar chart"]):
#         return handle_chart_request(last_user_message)
#     elif any(word in last_user_message for word in ["predict", "forecast", "future"]):
#         return handle_forecast_request(last_user_message)
#     elif any(word in last_user_message for word in ["past", "historical", "previous data"]):
#         return handle_historical_request(last_user_message)
#     else:
#         return handle_general_request(last_user_message)


# # ============ Chart Generation Logic ============

# def handle_chart_request(message: str):
#     """
#     We'll parse a month/year from the user if present. Then filter predictions_df to that month/year.
#     Then group by PredictedEvent, count how many times each event occurs, and build a bar chart.
#     Return { "assistant_message": "...", "new_graph": { "desc": "...", "imageBase64": "..." } }.
#     """
#     m, y = parse_month_year_from_text(message)
#     # If not found, just pick the month/year from the last_date_in_data + 1 month
#     # but we'll keep it simple: we can just default to the entire predictions_df
#     # or the last month. Let's do entire predictions_df for now, or we can do the next 30 days.

#     df_chart = predictions_df.copy()
#     if m and y:
#         # Filter the year-month
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         # fallback
#         return {
#             "assistant_message": "No predictions found for that month/year. Try again or pick another date.",
#         }

#     # group by PredictedEvent
#     event_counts = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     # 'PredictedEvent'  'TransformerID' (# of rows)

#     fig, ax = plt.subplots(figsize=(6,4))
#     ax.bar(event_counts["PredictedEvent"], event_counts["TransformerID"], color='skyblue')
#     ax.set_title("Histogram of Predicted Events")
#     ax.set_xlabel("Predicted Event")
#     ax.set_ylabel("Count of Occurrences")
#     plt.xticks(rotation=45)

#     # encode to base64
#     pngImage = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(pngImage, format="png")
#     pngImage.seek(0)
#     encoded = base64.b64encode(pngImage.getvalue()).decode('utf-8')
#     plt.close(fig)

#     desc_txt = f"Bar Chart of predicted events for month={m or 'any'}, year={y or 'any'}"
#     return {
#         "assistant_message": f"Here is a histogram of predicted events for the specified month/year.",
#         "new_graph": {
#             "desc": desc_txt,
#             "imageBase64": encoded
#         }
#     }


# # ============ Forecast, Historical, General ============

# def handle_forecast_request(message: str):
#     """Look up the transformer's date in predictions_df if we can parse them from user text."""
#     t_id = parse_transformer_id(message)
#     dt = parse_date_from_text(message)

#     if t_id and dt:
#         date_str = dt.date().isoformat()
#         subset = predictions_df[
#             (predictions_df["TransformerID"] == t_id)
#             & (predictions_df["Timestamp"] == date_str)
#         ]
#         if not subset.empty:
#             row = subset.iloc[0]
#             return {
#                 "assistant_message": f"For {t_id} on {row['Timestamp']}, the predicted event is: {row['PredictedEvent']}"
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     "No matching day found in the 30-day future predictions.\n"
#                     f"Here's a small sample:\n\n{predictions_df.head(5)}"
#                 )
#             }
#     else:
#         # If TID but no date => show all future for that TID
#         if t_id and not dt:
#             sub2 = predictions_df[predictions_df["TransformerID"] == t_id]
#             if not sub2.empty:
#                 return {
#                     "assistant_message": (
#                         f"No specific date found, showing all future predictions for {t_id}:\n\n"
#                         f"{sub2.head(10)}"
#                     )
#                 }
#         # If no TID
#         return {
#             "assistant_message": (
#                 "I need a Transformer ID (e.g., TX-0003) and optionally a date (e.g., 20 Jan 2025) "
#                 "to provide a forecast. Here's a small sample:\n\n"
#                 f"{predictions_df.head(5)}"
#             )
#         }

# def handle_historical_request(message: str):
#     """
#     If user has TID + date => single row
#     If user has TID only => show all rows for that TID
#     else => fallback
#     """
#     t_id = parse_transformer_id(message)
#     dt = parse_date_from_text(message)

#     if t_id and dt:
#         date_str = dt.date().isoformat()
#         subset = historical_df[
#             (historical_df["TransformerID"] == t_id)
#             & (historical_df["Timestamp"] == date_str)
#         ]
#         if not subset.empty:
#             row = subset.iloc[0]
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
#                     "Additional columns:\n"
#                     f"Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
#                 )
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     f"No exact row found for {t_id} on {date_str}.\n"
#                     "Try a different date or see a sample:\n\n"
#                     f"{historical_df.head(5)}"
#                 )
#             }

#     elif t_id and not dt:
#         # Show all historical data for that TID, up to 10 rows
#         sub2 = historical_df[historical_df["TransformerID"] == t_id]
#         if not sub2.empty:
#             return {
#                 "assistant_message": (
#                     f"All historical rows for {t_id} (showing up to 10):\n\n"
#                     f"{sub2.head(10)}"
#                 )
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     f"No historical rows found for {t_id}.\n"
#                     f"Here is a sample:\n\n{historical_df.head(5)}"
#                 )
#             }

#     else:
#         # No TID => fallback
#         return {
#             "assistant_message": (
#                 "I need a Transformer ID and optionally a date to look up historical data.\n"
#                 "For example: 'Show me TX-0003 on 1st Jan 2024'.\n"
#                 f"Here's a sample:\n\n{historical_df.head(5)}"
#             )
#         }

# def handle_general_request(message: str):
#     """
#     For general conversation. We'll call GPT with no large dataset (to avoid token issues).
#     """
#     system_prompt = (
#         "You are a helpful assistant that can talk about transformer data, events, and predictions. "
#         "If user needs a forecast, they must specify a date + transformer ID. "
#         "If user needs historical data, they must specify a transformer ID, optionally with a date. "
#         "If user wants a chart, they can say 'chart' or 'histogram'. "
#         "Otherwise, respond helpfully."
#     )
#     response_text = ask_openai_general(system_prompt, message)
#     response_text = re.sub(r"```.*?```", "", response_text, flags=re.DOTALL)
#     return {"assistant_message": response_text}


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)

# Version 6
# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request
# import io
# import warnings

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import datetime, timedelta
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# warnings.filterwarnings("ignore")

# load_dotenv()

# CHAT_GPT_MODEL_VERSION = "gpt-4o"
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner", "riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user", "bots": ["demandPlanner", "riskManagement", "inventoryManagement"]},
# }


# # ============ 1) Data Loading / Feature Engineering / Model Training ============

# def create_features(df, lags=4, rolling_window=3):
#     """Create additional columns (Resistance, Conductance, lags, rolling stats) for each transformer."""
#     df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
#     df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

#     df = df.sort_values(by=["Timestamp", "TransformerID"])
#     df["Timestamp"] = pd.to_datetime(df["Timestamp"])

#     # Basic time features
#     df["Year"] = df["Timestamp"].dt.year
#     df["Month"] = df["Timestamp"].dt.month
#     df["Day"] = df["Timestamp"].dt.day
#     df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

#     # Lag features
#     for lag in range(1, lags + 1):
#         for col in [
#             "Voltage", "Current", "Power",
#             "Resistance", "Conductance",
#             "Temperature", "LoadPercentage", "OilLevel"
#         ]:
#             df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

#     # Rolling mean/std
#     for col in [
#         "Voltage", "Current", "Power",
#         "Resistance", "Conductance",
#         "Temperature", "LoadPercentage", "OilLevel"
#     ]:
#         df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).mean()
#         )
#         df[f"{col}_rolling_std"] = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).std()
#         )

#     df = df.dropna().reset_index(drop=True)
#     return df

# def preprocess_data(df):
#     """Encode 'Event' as the classification target, do a time-based 80/20 split."""
#     from sklearn.preprocessing import LabelEncoder

#     label_encoder_event = LabelEncoder()
#     df["EventEncoded"] = label_encoder_event.fit_transform(df["Event"])

#     features = [
#         c for c in df.columns
#         if ("_lag" in c or "_rolling" in c or c in ["Year", "Month", "Day", "DayOfWeek"])
#     ]
#     target = "EventEncoded"

#     train_size = int(len(df) * 0.8)
#     X_train = df[features].iloc[:train_size]
#     y_train = df[target].iloc[:train_size]
#     X_test  = df[features].iloc[train_size:]
#     y_test  = df[target].iloc[train_size:]
#     return X_train, X_test, y_train, y_test, label_encoder_event, features

# def train_xgboost_model(X_train, y_train, X_test, y_test):
#     xgb_model = xgb.XGBClassifier(
#         objective="multi:softmax",
#         eval_metric="mlogloss",
#         use_label_encoder=False,
#         max_depth=None,
#         n_estimators=100,
#         learning_rate=0.3,
#         subsample=1,
#         gamma=0,
#         min_child_weight=1,
#         colsample_bytree=0.9,
#         random_state=42
#     )
#     xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
#     return xgb_model

# def predict_event(transformer_id, timestamp, df, model, label_encoder_event, features, lags=4):
#     """Predict the 'Event' for a single (TransformerID, future date)."""
#     timestamp = pd.to_datetime(timestamp)
#     recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
#     if recent_data.empty or len(recent_data) < lags:
#         return "Insufficient data"

#     row = {
#         "Year": timestamp.year,
#         "Month": timestamp.month,
#         "Day": timestamp.day,
#         "DayOfWeek": timestamp.weekday()
#     }
#     for lag in range(1, lags + 1):
#         for col in [
#             "Voltage","Current","Power","Resistance","Conductance",
#             "Temperature","LoadPercentage","OilLevel"
#         ]:
#             row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

#     for col in [
#         "Voltage","Current","Power","Resistance","Conductance",
#         "Temperature","LoadPercentage","OilLevel"
#     ]:
#         row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
#         row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

#     input_df = pd.DataFrame([row])
#     # match training columns
#     for needed_col in features:
#         if needed_col not in input_df.columns:
#             input_df[needed_col] = 0.0

#     input_df = input_df[features]
#     pred_code = model.predict(input_df)[0]
#     return label_encoder_event.inverse_transform([pred_code])[0]

# def generate_one_month_predictions(df, model, label_encoder_event, features):
#     """
#     Generate daily predictions for ~30 days after the last date in the dataset
#     for each transformer ID.
#     """
#     future_rows = []
#     t_ids = df["TransformerID"].unique()
#     df_sorted = df.sort_values("Timestamp")
#     last_date_in_data = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])
#     n_days = 30

#     for t in t_ids:
#         for offset in range(1, n_days + 1):
#             future_date = last_date_in_data + timedelta(days=offset)
#             result = predict_event(
#                 transformer_id=t,
#                 timestamp=future_date,
#                 df=df,
#                 model=model,
#                 label_encoder_event=label_encoder_event,
#                 features=features,
#                 lags=4
#             )
#             future_rows.append({
#                 "TransformerID": t,
#                 "Timestamp": str(future_date.date()),
#                 "PredictedEvent": result
#             })
#     return pd.DataFrame(future_rows)


# # ============ Load Data, Build Model, Prepare Predictions ============

# df_enu = pd.read_csv("Expanded_TransformersEventData.csv")
# df_enu = create_features(df_enu, lags=4, rolling_window=3)
# X_train, X_test, y_train, y_test, le_event, feat_cols = preprocess_data(df_enu)
# xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

# historical_df = df_enu.copy()
# predictions_df = generate_one_month_predictions(
#     df=historical_df,
#     model=xgb_model,
#     label_encoder_event=le_event,
#     features=feat_cols
# )


# # ============ 2) Utility: Parsing Transformers, Dates, etc. ============

# def parse_transformer_id(message: str) -> str:
#     pattern = r"(TX-\d{4})"
#     match = re.search(pattern, message.upper())
#     if match:
#         return match.group(1).upper()
#     return ""

# def parse_date_from_text(message: str) -> datetime or None:
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }

#     all_nums = re.findall(r"\d+", message)
#     possible_month = None
#     for mm in months_map:
#         if mm in message.upper():
#             possible_month = mm
#             break

#     day_candidate = None
#     year_candidate = None

#     for num in all_nums:
#         val = int(num)
#         if 1 <= val <= 31 and day_candidate is None:
#             day_candidate = val
#         if 1900 <= val <= 2100 and year_candidate is None:
#             year_candidate = val

#     if day_candidate and possible_month and year_candidate:
#         m = months_map[possible_month]
#         try:
#             return datetime(year_candidate, m, day_candidate)
#         except:
#             return None

#     # fallback if user typed 2025-01-20
#     iso_pattern = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
#     iso_match = re.search(iso_pattern, message)
#     if iso_match:
#         y = int(iso_match.group(1))
#         m = int(iso_match.group(2))
#         d = int(iso_match.group(3))
#         try:
#             return datetime(y, m, d)
#         except:
#             return None

#     return None

# def parse_month_year_from_text(message: str):
#     """For charts: parse 'January 2025', returning (month, year) or (None,None)."""
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     possible_month = None
#     for mm in months_map:
#         if mm in message.upper():
#             possible_month = mm
#             break

#     year_candidate = None
#     all_nums = re.findall(r"\d+", message)
#     for num in all_nums:
#         val = int(num)
#         if 1900 <= val <= 2100:
#             year_candidate = val
#             break

#     if possible_month and year_candidate:
#         return (months_map[possible_month], year_candidate)
#     else:
#         return (None, None)


# # ============ 3) The Chat Endpoints / GPT Helpers ============

# def ask_openai_general(instruction: str, content: str):
#     """Call GPT for a general conversation (no big dataset)."""
#     try:
#         gpt_messages = [
#             {"role": "system", "content": instruction},
#             {"role": "user", "content": content}
#         ]
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=gpt_messages,
#             temperature=0
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatPayload(BaseModel):
#     messages: List[ChatMessage]


# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     username = form_data.username
#     password = form_data.password
#     if username not in USERS or USERS[username]["password"] != password:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
#     response = JSONResponse(content={"message": "Login successful", "user": USERS[username]})
#     response.set_cookie(key="session", value=username, httponly=True)
#     return response

# @app.post("/logout")
# async def logout():
#     response = JSONResponse(content={"message": "Logged out successfully"})
#     response.delete_cookie("session")
#     return response

# @app.get("/user")
# async def get_user(request: Request):
#     session = request.cookies.get("session")
#     if not session or session not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
#     return {"username": session}

# @app.post("/upload")
# async def upload(file: UploadFile = File(...)):
#     """Upload a CSV file (if you want to re-train)."""
#     contents = await file.read()
#     decoded = contents.decode("utf-8")
#     _df_temp = pd.read_csv(StringIO(decoded))
#     return {"filename": file.filename, "message": "File uploaded successfully!"}


# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     """
#     The main endpoint the frontend calls with the entire conversation.
#     We check if user wants forecast, historical, bar chart, pie chart, or general.
#     """
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_message = payload.messages[-1].content.lower()

#     # Decide if user wants pie chart, bar/histogram, forecast, historical, or general
#     if "pie chart" in last_message:
#         return handle_pie_chart_request(last_message)
#     elif any(w in last_message for w in ["bar chart","histogram","chart"]):
#         return handle_bar_chart_request(last_message)
#     elif any(word in last_message for word in ["predict","forecast","future"]):
#         return handle_forecast_request(last_message)
#     elif any(word in last_message for word in ["past","historical","previous data"]):
#         return handle_historical_request(last_message)
#     else:
#         return handle_general_request(last_message)


# # ============ Chart Generation (Bar or Pie) ============

# def handle_bar_chart_request(message: str):
#     """
#     1) parse TID
#     2) parse month/year
#     3) filter predictions
#     4) produce single bar chart
#     """
#     t_id = parse_transformer_id(message)
#     m, y = parse_month_year_from_text(message)

#     data_for_chart = predictions_df.copy()
#     if t_id:
#         data_for_chart = data_for_chart[data_for_chart["TransformerID"] == t_id]
#     if m and y:
#         data_for_chart = data_for_chart[data_for_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if data_for_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     event_counts = data_for_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     event_counts.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(6,4))
#     ax.bar(event_counts["PredictedEvent"], event_counts["Count"], color="skyblue")
#     ax.set_title("Bar Chart of Predicted Events")
#     ax.set_xlabel("Predicted Event")
#     ax.set_ylabel("Count")
#     plt.xticks(rotation=45)

#     out_buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(out_buf, format="png")
#     out_buf.seek(0)
#     encoded = base64.b64encode(out_buf.getvalue()).decode("utf-8")
#     plt.close(fig)

#     desc = f"Bar Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message": "Here is the bar chart for the specified filters.",
#         "new_graph": [{
#             "desc": desc,
#             "imageBase64": encoded
#         }]
#     }

# def handle_pie_chart_request(message: str):
#     """
#     1) parse TID
#     2) parse month/year
#     3) filter predictions
#     4) produce single pie chart
#     """
#     t_id = parse_transformer_id(message)
#     m, y = parse_month_year_from_text(message)

#     data_for_chart = predictions_df.copy()
#     if t_id:
#         data_for_chart = data_for_chart[data_for_chart["TransformerID"] == t_id]
#     if m and y:
#         data_for_chart = data_for_chart[data_for_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if data_for_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     event_counts = data_for_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     event_counts.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(5,5))
#     ax.pie(event_counts["Count"], labels=event_counts["PredictedEvent"], autopct="%1.1f%%", startangle=140)
#     ax.set_title("Pie Chart of Predicted Events")

#     out_buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(out_buf, format="png")
#     out_buf.seek(0)
#     encoded = base64.b64encode(out_buf.getvalue()).decode("utf-8")
#     plt.close(fig)

#     desc = f"Pie Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message": "Here is the pie chart for the specified filters.",
#         "new_graph": [{
#             "desc": desc,
#             "imageBase64": encoded
#         }]
#     }


# # ============ Forecast, Historical, General ============

# def handle_forecast_request(message: str):
#     t_id = parse_transformer_id(message)
#     dt = parse_date_from_text(message)

#     if t_id and dt:
#         date_str = dt.date().isoformat()
#         subset = predictions_df[
#             (predictions_df["TransformerID"] == t_id)
#             & (predictions_df["Timestamp"] == date_str)
#         ]
#         if not subset.empty:
#             row = subset.iloc[0]
#             return {
#                 "assistant_message": f"For {t_id} on {row['Timestamp']}, the predicted event is: {row['PredictedEvent']}"
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     "No matching day found in the 30-day future predictions.\n"
#                     f"Here's a small sample:\n\n{predictions_df.head(5)}"
#                 )
#             }
#     elif t_id and not dt:
#         sub_df = predictions_df[predictions_df["TransformerID"] == t_id]
#         if not sub_df.empty:
#             return {
#                 "assistant_message": (
#                     f"No specific date found, so showing next 10 days for {t_id}:\n\n"
#                     f"{sub_df.head(10)}"
#                 )
#             }
#     else:
#         return {
#             "assistant_message": (
#                 "I need a Transformer ID (e.g., TX-0003) and optionally a date (e.g., 20 Jan 2025) "
#                 "to provide a forecast. Here's a small sample:\n\n"
#                 f"{predictions_df.head(5)}"
#             )
#         }

# def handle_historical_request(message: str):
#     t_id = parse_transformer_id(message)
#     dt = parse_date_from_text(message)

#     if t_id and dt:
#         date_str = dt.date().isoformat()
#         subset = historical_df[
#             (historical_df["TransformerID"] == t_id)
#             & (historical_df["Timestamp"] == date_str)
#         ]
#         if not subset.empty:
#             row = subset.iloc[0]
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
#                     "Additional columns:\n"
#                     f"Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
#                 )
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     f"No exact row found for {t_id} on {date_str}.\n"
#                     "Try a different date or see a sample:\n\n"
#                     f"{historical_df.head(5)}"
#                 )
#             }
#     elif t_id and not dt:
#         sub_df = historical_df[historical_df["TransformerID"] == t_id]
#         if not sub_df.empty:
#             return {
#                 "assistant_message": (
#                     f"All historical rows for {t_id} (showing up to 10):\n\n"
#                     f"{sub_df.head(10)}"
#                 )
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     f"No historical rows found for {t_id}.\n"
#                     f"Here is a sample:\n\n{historical_df.head(5)}"
#                 )
#             }
#     else:
#         return {
#             "assistant_message": (
#                 "I need a Transformer ID and optionally a date to look up historical data.\n"
#                 "For example: 'Show me TX-0003 on 1st Jan 2024'.\n"
#                 f"Here's a sample:\n\n{historical_df.head(5)}"
#             )
#         }

# def handle_general_request(message: str):
#     system_prompt = (
#         "You are a helpful assistant that can talk about transformer data, events, and predictions. "
#         "If user needs a forecast, they must specify a date + transformer ID. "
#         "If user needs historical data, they must specify a transformer ID, optionally with a date. "
#         "If user wants a chart, they can say 'chart' or 'histogram' or 'pie chart'. "
#         "Otherwise, respond helpfully."
#     )
#     response_text = ask_openai_general(system_prompt, message)
#     # remove triple-backtick code fences
#     response_text = re.sub(r"```.*?```", "", response_text, flags=re.DOTALL)
#     return {"assistant_message": response_text}


# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)


# Version 7 
# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request
# import io
# import warnings

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import datetime, timedelta
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# warnings.filterwarnings("ignore")

# load_dotenv()

# CHAT_GPT_MODEL_VERSION = "gpt-4o"
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner", "riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user", "bots": ["demandPlanner", "riskManagement", "inventoryManagement"]},
# }

# # ============ 1) Data Loading / Feature Engineering / Model Training ============

# def create_features(df, lags=4, rolling_window=3):
#     df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
#     df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

#     df = df.sort_values(by=["Timestamp", "TransformerID"])
#     df["Timestamp"] = pd.to_datetime(df["Timestamp"])

#     # Basic time features
#     df["Year"] = df["Timestamp"].dt.year
#     df["Month"] = df["Timestamp"].dt.month
#     df["Day"] = df["Timestamp"].dt.day
#     df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

#     # Lag features
#     for lag in range(1, lags + 1):
#         for col in [
#             "Voltage", "Current", "Power",
#             "Resistance", "Conductance",
#             "Temperature", "LoadPercentage", "OilLevel"
#         ]:
#             df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

#     # Rolling mean/std
#     for col in [
#         "Voltage", "Current", "Power",
#         "Resistance", "Conductance",
#         "Temperature", "LoadPercentage", "OilLevel"
#     ]:
#         df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(lambda x: x.rolling(rolling_window).mean())
#         df[f"{col}_rolling_std"]  = df.groupby("TransformerID")[col].transform(lambda x: x.rolling(rolling_window).std())

#     df = df.dropna().reset_index(drop=True)
#     return df

# def preprocess_data(df):
#     from sklearn.preprocessing import LabelEncoder
#     label_encoder_event = LabelEncoder()
#     df["EventEncoded"] = label_encoder_event.fit_transform(df["Event"])

#     features = [
#         c for c in df.columns
#         if ("_lag" in c or "_rolling" in c or c in ["Year", "Month", "Day", "DayOfWeek"])
#     ]
#     target = "EventEncoded"

#     train_size = int(len(df) * 0.8)
#     X_train = df[features].iloc[:train_size]
#     y_train = df[target].iloc[:train_size]
#     X_test  = df[features].iloc[train_size:]
#     y_test  = df[target].iloc[train_size:]

#     return X_train, X_test, y_train, y_test, label_encoder_event, features

# def train_xgboost_model(X_train, y_train, X_test, y_test):
#     xgb_model = xgb.XGBClassifier(
#         objective="multi:softmax",
#         eval_metric="mlogloss",
#         use_label_encoder=False,
#         max_depth=None,
#         n_estimators=100,
#         learning_rate=0.3,
#         subsample=1,
#         gamma=0,
#         min_child_weight=1,
#         colsample_bytree=0.9,
#         random_state=42
#     )
#     xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
#     return xgb_model

# def predict_event(transformer_id, timestamp, df, model, label_encoder_event, features, lags=4):
#     timestamp = pd.to_datetime(timestamp)
#     recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
#     if recent_data.empty or len(recent_data) < lags:
#         return "Insufficient data"

#     row = {
#         "Year": timestamp.year,
#         "Month": timestamp.month,
#         "Day": timestamp.day,
#         "DayOfWeek": timestamp.weekday()
#     }
#     for lag in range(1, lags + 1):
#         for col in [
#             "Voltage","Current","Power","Resistance","Conductance",
#             "Temperature","LoadPercentage","OilLevel"
#         ]:
#             row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

#     for col in [
#         "Voltage","Current","Power","Resistance","Conductance",
#         "Temperature","LoadPercentage","OilLevel"
#     ]:
#         row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
#         row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

#     input_df = pd.DataFrame([row])
#     for needed_col in features:
#         if needed_col not in input_df.columns:
#             input_df[needed_col] = 0.0

#     input_df = input_df[features]
#     pred_code = model.predict(input_df)[0]
#     return label_encoder_event.inverse_transform([pred_code])[0]

# def generate_one_month_predictions(df, model, label_encoder_event, features):
#     future_rows = []
#     t_ids = df["TransformerID"].unique()
#     df_sorted = df.sort_values("Timestamp")
#     last_date_in_data = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])
#     n_days = 30

#     for t in t_ids:
#         for offset in range(1, n_days+1):
#             future_date = last_date_in_data + timedelta(days=offset)
#             result = predict_event(
#                 transformer_id=t,
#                 timestamp=future_date,
#                 df=df,
#                 model=model,
#                 label_encoder_event=label_encoder_event,
#                 features=features,
#                 lags=4
#             )
#             future_rows.append({
#                 "TransformerID": t,
#                 "Timestamp": str(future_date.date()),
#                 "PredictedEvent": result
#             })
#     return pd.DataFrame(future_rows)


# # Load data and train
# df_enu = pd.read_csv("Expanded_TransformersEventData.csv")
# df_enu = create_features(df_enu, lags=4, rolling_window=3)
# X_train, X_test, y_train, y_test, le_event, feat_cols = preprocess_data(df_enu)
# xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

# historical_df = df_enu.copy()
# predictions_df = generate_one_month_predictions(
#     df=historical_df,
#     model=xgb_model,
#     label_encoder_event=le_event,
#     features=feat_cols
# )

# # ============ 2) Utility Parsers ============

# def parse_transformer_id(message: str) -> str:
#     pattern = r"(TX-\d{4})"
#     match = re.search(pattern, message.upper())
#     if match:
#         return match.group(1).upper()
#     return ""

# def parse_date_from_text(message: str) -> datetime or None:
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     all_nums = re.findall(r"\d+", message)
#     possible_month = None
#     for mm in months_map:
#         if mm in message.upper():
#             possible_month = mm
#             break

#     day_candidate = None
#     year_candidate = None

#     for num in all_nums:
#         val = int(num)
#         if 1 <= val <= 31 and day_candidate is None:
#             day_candidate = val
#         if 1900 <= val <= 2100 and year_candidate is None:
#             year_candidate = val

#     if day_candidate and possible_month and year_candidate:
#         m = months_map[possible_month]
#         try:
#             return datetime(year_candidate, m, day_candidate)
#         except:
#             return None

#     iso_pattern = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
#     iso_match = re.search(iso_pattern, message)
#     if iso_match:
#         y = int(iso_match.group(1))
#         mm = int(iso_match.group(2))
#         dd = int(iso_match.group(3))
#         try:
#             return datetime(y, mm, dd)
#         except:
#             return None

#     return None

# def parse_month_year_from_text(message: str):
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     possible_month = None
#     for mm in months_map:
#         if mm in message.upper():
#             possible_month = mm
#             break
#     year_candidate = None
#     all_nums = re.findall(r"\d+", message)
#     for num in all_nums:
#         val = int(num)
#         if 1900 <= val <= 2100:
#             year_candidate = val
#             break

#     if possible_month and year_candidate:
#         return (months_map[possible_month], year_candidate)
#     else:
#         return (None, None)

# def ask_openai_general(instruction: str, content: str):
#     try:
#         gpt_messages = [
#             {"role": "system", "content": instruction},
#             {"role": "user", "content": content}
#         ]
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=gpt_messages,
#             temperature=0
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatPayload(BaseModel):
#     messages: List[ChatMessage]

# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     username = form_data.username
#     password = form_data.password
#     if username not in USERS or USERS[username]["password"] != password:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
#     response = JSONResponse(content={"message": "Login successful", "user": USERS[username]})
#     response.set_cookie(key="session", value=username, httponly=True)
#     return response

# @app.post("/logout")
# async def logout():
#     response = JSONResponse(content={"message": "Logged out successfully"})
#     response.delete_cookie("session")
#     return response

# @app.get("/user")
# async def get_user(request: Request):
#     session = request.cookies.get("session")
#     if not session or session not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
#     return {"username": session}

# @app.post("/upload")
# async def upload(file: UploadFile = File(...)):
#     contents = await file.read()
#     decoded = contents.decode("utf-8")
#     _df_temp = pd.read_csv(StringIO(decoded))
#     return {"filename": file.filename, "message": "File uploaded successfully!"}

# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_msg = payload.messages[-1].content.lower()

#     if "pie chart" in last_msg:
#         return handle_pie_chart_request(last_msg)
#     elif any(w in last_msg for w in ["bar chart","histogram","chart"]):
#         return handle_bar_chart_request(last_msg)
#     elif any(word in last_msg for word in ["predict","forecast","future"]):
#         return handle_forecast_request(last_msg)
#     elif any(word in last_msg for word in ["past","historical","previous data"]):
#         return handle_historical_request(last_msg)
#     else:
#         return handle_general_request(last_msg)

# # ============ Chart Generation (Bar or Pie) ============

# def handle_bar_chart_request(message: str):
#     t_id = parse_transformer_id(message)
#     m, y = parse_month_year_from_text(message)

#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     event_counts = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     event_counts.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(6,4))
#     ax.bar(event_counts["PredictedEvent"], event_counts["Count"], color="skyblue")
#     ax.set_title("Bar Chart of Predicted Events")
#     ax.set_xlabel("Predicted Event")
#     ax.set_ylabel("Count")
#     plt.xticks(rotation=45)

#     out_buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(out_buf, format="png")
#     out_buf.seek(0)
#     encoded = base64.b64encode(out_buf.getvalue()).decode("utf-8")
#     plt.close(fig)

#     desc = f"Bar Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message": "Here is the bar chart for the specified filters.",
#         "new_graph": {
#             "desc": desc,
#             "imageBase64": encoded
#         }
#     }

# def handle_pie_chart_request(message: str):
#     t_id = parse_transformer_id(message)
#     m, y = parse_month_year_from_text(message)

#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     event_counts = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     event_counts.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(5,5))
#     ax.pie(event_counts["Count"], labels=event_counts["PredictedEvent"], autopct="%1.1f%%", startangle=140)
#     ax.set_title("Pie Chart of Predicted Events")

#     out_buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(out_buf, format="png")
#     out_buf.seek(0)
#     encoded = base64.b64encode(out_buf.getvalue()).decode("utf-8")
#     plt.close(fig)

#     desc = f"Pie Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message": "Here is the pie chart for the specified filters.",
#         "new_graph": {
#             "desc": desc,
#             "imageBase64": encoded
#         }
#     }

# # ============ Forecast, Historical, General ============

# def handle_forecast_request(message: str):
#     t_id = parse_transformer_id(message)
#     dt = parse_date_from_text(message)
#     if t_id and dt:
#         date_str = dt.date().isoformat()
#         subset = predictions_df[
#             (predictions_df["TransformerID"] == t_id)
#             & (predictions_df["Timestamp"] == date_str)
#         ]
#         if not subset.empty:
#             row = subset.iloc[0]
#             return {
#                 "assistant_message": f"For {t_id} on {row['Timestamp']}, the predicted event is: {row['PredictedEvent']}"
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     "No matching day found in the 30-day future predictions.\n"
#                     f"Here's a small sample:\n\n{predictions_df.head(5)}"
#                 )
#             }
#     elif t_id and not dt:
#         sub_df = predictions_df[predictions_df["TransformerID"] == t_id]
#         if not sub_df.empty:
#             return {
#                 "assistant_message": (
#                     f"No specific date found, so showing next 10 days for {t_id}:\n\n"
#                     f"{sub_df.head(10)}"
#                 )
#             }
#     else:
#         return {
#             "assistant_message": (
#                 "I need a Transformer ID (e.g., TX-0003) and optionally a date (e.g., 20 Jan 2025) "
#                 "to provide a forecast. Here's a small sample:\n\n"
#                 f"{predictions_df.head(5)}"
#             )
#         }

# def handle_historical_request(message: str):
#     t_id = parse_transformer_id(message)
#     dt = parse_date_from_text(message)
#     if t_id and dt:
#         date_str = dt.date().isoformat()
#         subset = historical_df[
#             (historical_df["TransformerID"] == t_id)
#             & (historical_df["Timestamp"] == date_str)
#         ]
#         if not subset.empty:
#             row = subset.iloc[0]
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
#                     "Additional columns:\n"
#                     f"Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
#                 )
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     f"No exact row found for {t_id} on {date_str}.\n"
#                     "Try a different date or see a sample:\n\n"
#                     f"{historical_df.head(5)}"
#                 )
#             }
#     elif t_id and not dt:
#         sub_df = historical_df[historical_df["TransformerID"] == t_id]
#         if not sub_df.empty:
#             return {
#                 "assistant_message": (
#                     f"All historical rows for {t_id} (showing up to 10):\n\n"
#                     f"{sub_df.head(10)}"
#                 )
#             }
#         else:
#             return {
#                 "assistant_message": (
#                     f"No historical rows found for {t_id}.\n"
#                     f"Here is a sample:\n\n{historical_df.head(5)}"
#                 )
#             }
#     else:
#         return {
#             "assistant_message": (
#                 "I need a Transformer ID and optionally a date to look up historical data.\n"
#                 "For example: 'Show me TX-0003 on 1st Jan 2024'.\n"
#                 f"Here's a sample:\n\n{historical_df.head(5)}"
#             )
#         }

# def handle_general_request(message: str):
#     system_prompt = (
#         "You are a helpful assistant that can talk about transformer data, events, and predictions. "
#         "If user needs a forecast, they must specify a date + transformer ID. "
#         "If user needs historical data, they must specify a transformer ID, optionally with a date. "
#         "If user wants a chart, they can say 'chart' or 'histogram' or 'pie chart'. "
#         "Otherwise, respond helpfully."
#     )
#     response_text = ask_openai_general(system_prompt, message)
#     response_text = re.sub(r"```.*?```", "", response_text, flags=re.DOTALL)
#     return {"assistant_message": response_text}

# if __name__ == "__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)


# Version 8 
# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request
# import io
# import warnings

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import datetime, timedelta
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# warnings.filterwarnings("ignore")
# load_dotenv()

# CHAT_GPT_MODEL_VERSION = "gpt-4o"
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner", "riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user", "bots": ["demandPlanner", "riskManagement", "inventoryManagement"]},
# }

# # -----------------------------------------------------------------------
# # 1) Load Data, Feature Engineering, Model Training
# # -----------------------------------------------------------------------

# TRANSFORMER_IDS = ['TX-0003','TX-0009','TX-0010','TX-0012','TX-0037','TX-0046','TX-0049','TX-0052','TX-0058','TX-0072']

# def create_features(df, lags=4, rolling_window=3):
#     """Add columns like Resistance, Conductance, plus lag & rolling stats per TransformerID."""
#     df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
#     df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

#     df = df.sort_values(by=["Timestamp", "TransformerID"])
#     df["Timestamp"] = pd.to_datetime(df["Timestamp"])

#     df["Year"] = df["Timestamp"].dt.year
#     df["Month"] = df["Timestamp"].dt.month
#     df["Day"]   = df["Timestamp"].dt.day
#     df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

#     for lag in range(1, lags+1):
#         for col in ["Voltage","Current","Power","Resistance","Conductance","Temperature","LoadPercentage","OilLevel"]:
#             df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

#     for col in ["Voltage","Current","Power","Resistance","Conductance","Temperature","LoadPercentage","OilLevel"]:
#         df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(lambda x: x.rolling(rolling_window).mean())
#         df[f"{col}_rolling_std"]  = df.groupby("TransformerID")[col].transform(lambda x: x.rolling(rolling_window).std())

#     df = df.dropna().reset_index(drop=True)
#     return df

# def preprocess_data(df):
#     from sklearn.preprocessing import LabelEncoder
#     lb = LabelEncoder()
#     df["EventEncoded"] = lb.fit_transform(df["Event"])

#     features = [ c for c in df.columns if ("_lag" in c or "_rolling" in c or c in ["Year","Month","Day","DayOfWeek"]) ]
#     target = "EventEncoded"

#     train_size = int(len(df) * 0.8)
#     X_train = df[features].iloc[:train_size]
#     y_train = df[target].iloc[:train_size]
#     X_test  = df[features].iloc[train_size:]
#     y_test  = df[target].iloc[train_size:]
#     return X_train, X_test, y_train, y_test, lb, features

# def train_xgboost_model(X_train, y_train, X_test, y_test):
#     xgb_model = xgb.XGBClassifier(
#         objective="multi:softmax",
#         eval_metric="mlogloss",
#         use_label_encoder=False,
#         max_depth=None,
#         n_estimators=100,
#         learning_rate=0.3,
#         subsample=1,
#         gamma=0,
#         min_child_weight=1,
#         colsample_bytree=0.9,
#         random_state=42
#     )
#     xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
#     return xgb_model

# def predict_event(transformer_id, timestamp, df, model, label_enc, features, lags=4):
#     timestamp = pd.to_datetime(timestamp)
#     recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
#     if len(recent_data) < lags:
#         return "Insufficient data"

#     row = {
#         "Year": timestamp.year,
#         "Month": timestamp.month,
#         "Day": timestamp.day,
#         "DayOfWeek": timestamp.weekday()
#     }
#     for lag in range(1, lags+1):
#         for col in ["Voltage","Current","Power","Resistance","Conductance","Temperature","LoadPercentage","OilLevel"]:
#             row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

#     for col in ["Voltage","Current","Power","Resistance","Conductance","Temperature","LoadPercentage","OilLevel"]:
#         row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
#         row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

#     input_df = pd.DataFrame([row])
#     for needed_col in features:
#         if needed_col not in input_df.columns:
#             input_df[needed_col] = 0.0

#     input_df = input_df[features]
#     code = model.predict(input_df)[0]
#     return label_enc.inverse_transform([code])[0]

# def generate_one_month_predictions(df, model, label_enc, features):
#     """
#     For each ID in TRANSFORMER_IDS, generate daily predictions ~30 days after last date.
#     """
#     future_rows = []
#     df_sorted = df.sort_values("Timestamp")
#     last_date = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])
#     n_days = 30

#     # We'll only build predictions for the IDs you specifically listed:
#     for t_id in TRANSFORMER_IDS:
#         if (df["TransformerID"] == t_id).any():
#             # only if that ID is in df
#             for offset in range(1, n_days+1):
#                 future_date = last_date + timedelta(days=offset)
#                 pred = predict_event(
#                     transformer_id=t_id,
#                     timestamp=future_date,
#                     df=df,
#                     model=model,
#                     label_enc=label_enc,
#                     features=features
#                 )
#                 future_rows.append({
#                     "TransformerID": t_id,
#                     "Timestamp": str(future_date.date()),
#                     "PredictedEvent": pred
#                 })
#     return pd.DataFrame(future_rows)


# # Actually load
# df_raw = pd.read_csv("Expanded_TransformersEventData.csv")
# df_feat = create_features(df_raw, lags=4, rolling_window=3)
# X_train, X_test, y_train, y_test, label_event, feat_cols = preprocess_data(df_feat)
# xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

# historical_df = df_feat.copy()   # keep feature engineered historical
# predictions_df = generate_one_month_predictions(
#     df=historical_df,
#     model=xgb_model,
#     label_enc=label_event,
#     features=feat_cols
# )

# # 2) Helper parse
# def parse_transformer_id(msg: str) -> str:
#     pat = r"(TX-\d{4})"
#     match = re.search(pat, msg.upper())
#     return match.group(1).upper() if match else ""

# def parse_date_from_text(msg: str) -> datetime or None:
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     all_nums = re.findall(r"\d+", msg)
#     possible_month = None
#     for mm in months_map:
#         if mm in msg.upper():
#             possible_month = mm
#             break
#     day_candidate = None
#     year_candidate = None

#     for n in all_nums:
#         v = int(n)
#         if 1 <= v <= 31 and day_candidate is None:
#             day_candidate = v
#         if 1900 <= v <= 2100 and year_candidate is None:
#             year_candidate = v

#     if day_candidate and possible_month and year_candidate:
#         m = months_map[possible_month]
#         try:
#             return datetime(year_candidate, m, day_candidate)
#         except:
#             return None

#     iso_p = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
#     iso_m = re.search(iso_p, msg)
#     if iso_m:
#         yy = int(iso_m.group(1))
#         mm = int(iso_m.group(2))
#         dd = int(iso_m.group(3))
#         try:
#             return datetime(yy, mm, dd)
#         except:
#             return None
#     return None

# def parse_month_year_from_text(msg: str):
#     months_map = {
#         "JAN": 1,"JANUARY": 1,
#         "FEB": 2,"FEBRUARY": 2,
#         "MAR": 3,"MARCH": 3,
#         "APR": 4,"APRIL": 4,
#         "MAY": 5,
#         "JUN": 6,"JUNE": 6,
#         "JUL": 7,"JULY": 7,
#         "AUG": 8,"AUGUST": 8,
#         "SEP": 9,"SEPTEMBER": 9,
#         "OCT": 10,"OCTOBER": 10,
#         "NOV": 11,"NOVEMBER": 11,
#         "DEC": 12,"DECEMBER": 12
#     }
#     possible_month = None
#     for mm in months_map:
#         if mm in msg.upper():
#             possible_month = mm
#             break
#     year_candidate = None
#     nums = re.findall(r"\d+", msg)
#     for n in nums:
#         v = int(n)
#         if 1900 <= v <= 2100:
#             year_candidate = v
#             break
#     if possible_month and year_candidate:
#         return (months_map[possible_month], year_candidate)
#     else:
#         return (None, None)

# def ask_openai_general(instruction: str, content: str):
#     try:
#         msgs = [
#             {"role": "system", "content": instruction},
#             {"role": "user", "content": content}
#         ]
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=msgs,
#             temperature=0
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# # 3) Endpoints

# from pydantic import BaseModel
# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatPayload(BaseModel):
#     messages: List[ChatMessage]

# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     user = form_data.username
#     pwd  = form_data.password
#     if user not in USERS or USERS[user]["password"] != pwd:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
#     r = JSONResponse({"message": "Login successful", "user": USERS[user]})
#     r.set_cookie(key="session", value=user, httponly=True)
#     return r

# @app.post("/logout")
# async def logout():
#     r = JSONResponse({"message": "Logged out successfully"})
#     r.delete_cookie("session")
#     return r

# @app.get("/user")
# async def get_user(request: Request):
#     s = request.cookies.get("session")
#     if not s or s not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
#     return {"username": s}

# @app.post("/upload")
# async def upload(file: UploadFile = File(...)):
#     c = await file.read()
#     d = c.decode("utf-8")
#     _df_temp = pd.read_csv(StringIO(d))
#     return {"filename": file.filename, "message": "File uploaded successfully!"}

# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_text = payload.messages[-1].content.lower()

#     if "pie chart" in last_text:
#         return handle_pie_chart_request(last_text)
#     elif any(k in last_text for k in ["bar chart","histogram","chart"]):
#         return handle_bar_chart_request(last_text)
#     elif any(k in last_text for k in ["predict","forecast","future"]):
#         return handle_forecast_request(last_text)
#     elif any(k in last_text for k in ["past","historical","previous data"]):
#         return handle_historical_request(last_text)
#     else:
#         return handle_general_request(last_text)

# # 4) Chart logic
# def handle_bar_chart_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     m, y = parse_month_year_from_text(msg)

#     df_chart = predictions_df.copy()
#     # Only keep TID if found
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     # Only keep that month/year if found
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     # group by PredictedEvent
#     ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     ev_count.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(6,4))
#     ax.bar(ev_count["PredictedEvent"], ev_count["Count"], color="skyblue")
#     ax.set_title("Bar Chart of Predicted Events")
#     ax.set_xlabel("Predicted Event")
#     ax.set_ylabel("Count")
#     plt.xticks(rotation=45)

#     buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(buf, format="png")
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode()
#     plt.close(fig)

#     desc = f"Bar Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message": "Here is the bar chart for the specified filters.",
#         "new_graph": {
#             "desc": desc,
#             "imageBase64": b64
#         }
#     }

# def handle_pie_chart_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     m, y = parse_month_year_from_text(msg)

#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     ev_count.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(5,5))
#     ax.pie(ev_count["Count"], labels=ev_count["PredictedEvent"], autopct="%1.1f%%", startangle=140)
#     ax.set_title("Pie Chart of Predicted Events")

#     buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(buf, format="png")
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode()
#     plt.close(fig)

#     desc = f"Pie Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message": "Here is the pie chart for the specified filters.",
#         "new_graph": {
#             "desc": desc,
#             "imageBase64": b64
#         }
#     }

# # 5) Forecast, Historical, General
# def handle_forecast_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     dt = parse_date_from_text(msg)
#     if t_id and dt:
#         ds = dt.date().isoformat()
#         sub = predictions_df[(predictions_df["TransformerID"]==t_id) & (predictions_df["Timestamp"]==ds)]
#         if not sub.empty:
#             row = sub.iloc[0]
#             return {"assistant_message": f"For {t_id} on {row['Timestamp']}, the predicted event is: {row['PredictedEvent']}"}
#         else:
#             return {"assistant_message": f"No day found. Sample:\n\n{predictions_df.head(5)}"}
#     elif t_id and not dt:
#         sub2 = predictions_df[predictions_df["TransformerID"]==t_id]
#         if not sub2.empty:
#             return {"assistant_message": f"No date found, showing next 10 days:\n\n{sub2.head(10)}"}
#     else:
#         return {"assistant_message": f"Need TID + optional date. Example:\n{predictions_df.head(5)}"}

# def handle_historical_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     dt = parse_date_from_text(msg)
#     if t_id and dt:
#         ds = dt.date().isoformat()
#         sub = historical_df[(historical_df["TransformerID"]==t_id) & (historical_df["Timestamp"]==ds)]
#         if not sub.empty:
#             row = sub.iloc[0]
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
#                     f"Additional columns: Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
#                 )
#             }
#         else:
#             return {"assistant_message": f"No row found. Sample:\n{historical_df.head(5)}"}
#     elif t_id and not dt:
#         sub2 = historical_df[historical_df["TransformerID"]==t_id]
#         if not sub2.empty:
#             return {"assistant_message": f"All historical rows for {t_id}:\n\n{sub2.head(10)}"}
#         else:
#             return {"assistant_message": f"No historical rows found. Sample:\n{historical_df.head(5)}"}
#     else:
#         return {"assistant_message": f"Need TID, optionally a date. Sample:\n{historical_df.head(5)}"}

# def handle_general_request(msg: str):
#     system_prompt = (
#         "You are a helpful assistant about transformer data, events, predictions, charts. "
#         "We have 10 TIDs and if user wants a bar/pie chart, we group the entire predictions for that TID/month. "
#     )
#     ans = ask_openai_general(system_prompt, msg)
#     ans = re.sub(r"```.*?```", "", ans, flags=re.DOTALL)
#     return {"assistant_message": ans}


# if __name__=="__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)
    
# Version 9

# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request
# import io
# import warnings

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import shap
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# # from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import datetime, timedelta
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# warnings.filterwarnings("ignore")
# # load_dotenv()

# CHAT_GPT_MODEL_VERSION = "gpt-4o"
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner","riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user","bots":["demandPlanner","riskManagement","inventoryManagement"]},
# }

# # 10 known transformers:
# TRANSFORMER_IDS = [
#     "TX-0003","TX-0009","TX-0010","TX-0012",
#     "TX-0037","TX-0046","TX-0049","TX-0052","TX-0058","TX-0072"
# ]

# def create_features(df, lags=4, rolling_window=3):
#     """Add columns (Resistance, Conductance) plus lag & rolling stats per TransformerID."""
#     df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
#     df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

#     df = df.sort_values(by=["Timestamp","TransformerID"])
#     df["Timestamp"] = pd.to_datetime(df["Timestamp"])

#     df["Year"] = df["Timestamp"].dt.year
#     df["Month"] = df["Timestamp"].dt.month
#     df["Day"]   = df["Timestamp"].dt.day
#     df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

#     for lag in range(1, lags+1):
#         for col in [
#             "Voltage","Current","Power","Resistance","Conductance",
#             "Temperature","LoadPercentage","OilLevel"
#         ]:
#             df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

#     for col in [
#         "Voltage","Current","Power","Resistance","Conductance",
#         "Temperature","LoadPercentage","OilLevel"
#     ]:
#         df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).mean()
#         )
#         df[f"{col}_rolling_std"]  = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).std()
#         )

#     df = df.dropna().reset_index(drop=True)
#     return df

# def preprocess_data(df):
#     from sklearn.preprocessing import LabelEncoder
#     lb = LabelEncoder()
#     df["EventEncoded"] = lb.fit_transform(df["Event"])

#     features = [
#         c for c in df.columns
#         if ("_lag" in c or "_rolling" in c or c in ["Year","Month","Day","DayOfWeek"])
#     ]
#     target = "EventEncoded"

#     train_size = int(len(df) * 0.8)
#     X_train = df[features].iloc[:train_size]
#     y_train = df[target].iloc[:train_size]
#     X_test  = df[features].iloc[train_size:]
#     y_test  = df[target].iloc[train_size:]
#     return X_train, X_test, y_train, y_test, lb, features

# def train_xgboost_model(X_train, y_train, X_test, y_test):
#     xgb_model = xgb.XGBClassifier(
#         objective="multi:softmax",
#         eval_metric="mlogloss",
#         use_label_encoder=False,
#         max_depth=None,
#         n_estimators=100,
#         learning_rate=0.3,
#         subsample=1,
#         gamma=0,
#         min_child_weight=1,
#         colsample_bytree=0.9,
#         random_state=42
#     )
#     xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
#     return xgb_model

# def predict_event(transformer_id, timestamp, df, model, label_enc, lags=4):
#     """
#     Predict single future event from the last 'lags' rows of that ID,
#     plus top-3 SHAP feature influences.
#     """
#     timestamp = pd.to_datetime(timestamp)
#     recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
#     if len(recent_data) < lags:
#         return ("Insufficient data", [])

#     row = {
#         "Year": timestamp.year,
#         "Month": timestamp.month,
#         "Day": timestamp.day,
#         "DayOfWeek": timestamp.weekday()
#     }
#     for lag in range(1, lags+1):
#         for col in [
#             "Voltage","Current","Power","Resistance","Conductance",
#             "Temperature","LoadPercentage","OilLevel"
#         ]:
#             row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

#     for col in [
#         "Voltage","Current","Power","Resistance","Conductance",
#         "Temperature","LoadPercentage","OilLevel"
#     ]:
#         row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
#         row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

#     # input_df = pd.DataFrame([row])

#     # # Ensure columns match model’s training features
#     # for needed_col in features:
#     #     if needed_col not in input_df.columns:
#     #         input_df[needed_col] = 0.0
#     # input_df = input_df[features]
#     # Convert to DataFrame
#     input_df = pd.DataFrame([row])
 
#     # Ensure input matches training features
#     missing_cols = set(model.feature_names_in_) - set(input_df.columns)
# #     if missing_cols:
# #         print(f"Missing columns during prediction: {missing_cols}")
#     for col in missing_cols:
#         input_df[col] = df[col].mean()  # Fill missing columns with dataset-wide mean
 
#     # Drop any extra columns not in training data
#     input_df = input_df[model.feature_names_in_]

#     predicted_code = model.predict(input_df)[0]
#     predicted_event = label_enc.inverse_transform([predicted_code])[0]

#     # SHAP explanation
#     # explainer = shap.TreeExplainer(model)
#     # shap_values_all = explainer.shap_values(input_df, check_additivity=False)

#     # # Distinguish binary/single-class vs multi-class
#     # # shap_values_all can be 2D or 3D
#     # if len(shap_values_all) == input_df.shape[0]:
#     #     # single/binary class => shap_values_all is shape (1, n_features) or (n_rows, n_features)
#     #     # We want just the row:
#     #     shap_for_row = shap_values_all[0]
#     # else:
#     #     # multi-class => shap_values_all is shape (n_classes, n_rows, n_features)
#     #     shap_for_row = shap_values_all[predicted_code][0]

#     # # Force shap_for_row to be 1D numeric
#     # shap_for_row = np.array(shap_for_row).ravel()  # ensure 1D
#     # # Build up a list of (featureName, shapValue, % impact)
#     # # First compute total absolute shap
#     # total_abs = np.sum(np.abs(shap_for_row)) or 1e-9

#     # contributions = []
#     # for col_name, shap_val in zip(input_df.columns, shap_for_row):
#     #     # ensure shap_val is float
#     #     shap_float = float(shap_val)
#     #     pct = (abs(shap_float)/total_abs) * 100.0
#     #     contributions.append((col_name, shap_float, pct))

#     # # sort by absolute SHAP
#     # # (feature, shapval, pct)
#     # contributions.sort(key=lambda x: abs(x[1]), reverse=True)    
#     explainer = shap.TreeExplainer(model)
#     shap_values = explainer.shap_values(input_df)  # SHAP returns (1, 52, num_classes)
 
#     # Extract only the SHAP values for the predicted class
#     shap_values_array = shap_values[0, :, predicted_code]  # Select class dimension correctly
 
#     # Ensure shape consistency
#     if shap_values_array.shape[0] != len(input_df.columns):
#         raise ValueError(f"SHAP output shape mismatch: Expected {len(input_df.columns)}, got {shap_values_array.shape[0]}")
 
#     # Compute absolute values for normalization
#     total_shap_sum = sum(abs(value) for value in shap_values_array)
 
#     # Convert SHAP values to percentage impact
#     feature_contributions = sorted(
#         [(feature, value, abs(value) / total_shap_sum * 100) for feature, value in zip(input_df.columns, shap_values_array)],
#         key=lambda x: abs(x[1]),  # Sort by absolute SHAP value
#         reverse=True
#     )
#     top3 = feature_contributions[:3]

#     return (predicted_event, top3)

# def generate_one_month_predictions(df, model, label_enc, features):
#     """
#     For each ID in TRANSFORMER_IDS, generate daily predictions ~30 days after last date.
#     Also store top3 SHAP features in the result row.
#     """
#     future_rows = []
#     df_sorted = df.sort_values("Timestamp")
#     last_date = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])
#     n_days = 30

#     for t_id in TRANSFORMER_IDS:
#         if (df["TransformerID"] == t_id).any():
#             for offset in range(1, n_days+1):
#                 future_date = last_date + timedelta(days=offset)
#                 pred_event, top3 = predict_event(
#                     transformer_id=t_id,
#                     timestamp=future_date,
#                     df=df,
#                     model=model,
#                     label_enc=label_enc,
#                     # features=features,
#                     lags=4
#                 )
#                 future_rows.append({
#                     "TransformerID": t_id,
#                     "Timestamp": str(future_date.date()),
#                     "PredictedEvent": pred_event,
#                     "TopFeatures": top3[0]  # store the top-3 list
#                 })
#     return pd.DataFrame(future_rows)

# # Load data
# df_raw = pd.read_csv("Expanded_TransformersEventData.csv")
# df_feat = create_features(df_raw, lags=4, rolling_window=3)
# X_train, X_test, y_train, y_test, label_event, feat_cols = preprocess_data(df_feat)
# xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

# historical_df = df_feat.copy()
# predictions_df = generate_one_month_predictions(
#     df=historical_df,
#     model=xgb_model,
#     label_enc=label_event,
#     features=feat_cols
# )

# def parse_transformer_id(msg: str) -> str:
#     pat = r"(TX-\d{4})"
#     m = re.search(pat, msg.upper())
#     return m.group(1).upper() if m else ""

# def parse_date_from_text(msg: str) -> datetime or None:
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     all_nums = re.findall(r"\d+", msg)
#     found_month = None
#     for mm in months_map:
#         if mm in msg.upper():
#             found_month = mm
#             break
#     day_candidate = None
#     year_candidate = None

#     for x in all_nums:
#         v = int(x)
#         if 1 <= v <= 31 and day_candidate is None:
#             day_candidate = v
#         if 1900 <= v <= 2100 and year_candidate is None:
#             year_candidate = v

#     if day_candidate and found_month and year_candidate:
#         try:
#             return datetime(year_candidate, months_map[found_month], day_candidate)
#         except:
#             return None

#     iso_p = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
#     iso_m = re.search(iso_p, msg)
#     if iso_m:
#         yy = int(iso_m.group(1))
#         mm = int(iso_m.group(2))
#         dd = int(iso_m.group(3))
#         try:
#             return datetime(yy, mm, dd)
#         except:
#             return None
#     return None

# def parse_month_year_from_text(msg: str):
#     months_map = {
#         "JAN": 1,"JANUARY": 1,
#         "FEB": 2,"FEBRUARY": 2,
#         "MAR": 3,"MARCH": 3,
#         "APR": 4,"APRIL": 4,
#         "MAY": 5,
#         "JUN": 6,"JUNE": 6,
#         "JUL": 7,"JULY": 7,
#         "AUG": 8,"AUGUST": 8,
#         "SEP": 9,"SEPTEMBER": 9,
#         "OCT": 10,"OCTOBER": 10,
#         "NOV": 11,"NOVEMBER": 11,
#         "DEC": 12,"DECEMBER": 12
#     }
#     possible_month = None
#     for mm in months_map:
#         if mm in msg.upper():
#             possible_month = mm
#             break
#     year_candidate = None
#     nums = re.findall(r"\d+", msg)
#     for x in nums:
#         v = int(x)
#         if 1900 <= v <= 2100:
#             year_candidate = v
#             break
#     if possible_month and year_candidate:
#         return (months_map[possible_month], year_candidate)
#     else:
#         return (None, None)

# def ask_openai_general(instruction: str, content: str):
#     try:
#         msgs = [
#             {"role": "system", "content": instruction},
#             {"role": "user", "content": content}
#         ]
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=msgs,
#             temperature=0
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatPayload(BaseModel):
#     messages: List[ChatMessage]

# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     user = form_data.username
#     pwd = form_data.password
#     if user not in USERS or USERS[user]["password"] != pwd:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
#     r = JSONResponse({"message": "Login successful","user": USERS[user]})
#     r.set_cookie(key="session", value=user, httponly=True)
#     return r

# @app.post("/logout")
# async def logout():
#     r = JSONResponse({"message":"Logged out successfully"})
#     r.delete_cookie("session")
#     return r

# @app.get("/user")
# async def get_user(request: Request):
#     s = request.cookies.get("session")
#     if not s or s not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
#     return {"username": s}

# @app.post("/upload")
# async def upload(file: UploadFile=File(...)):
#     c = await file.read()
#     d = c.decode("utf-8")
#     _df_temp = pd.read_csv(StringIO(d))
#     return {"filename":file.filename,"message":"File uploaded successfully!"}

# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_text = payload.messages[-1].content.lower()

#     if "pie chart" in last_text:
#         return handle_pie_chart_request(last_text)
#     elif any(k in last_text for k in ["bar chart","histogram","chart"]):
#         return handle_bar_chart_request(last_text)
#     elif any(k in last_text for k in ["predict","forecast","future"]):
#         return handle_forecast_request(last_text)
#     elif any(k in last_text for k in ["past","historical","previous data"]):
#         return handle_historical_request(last_text)
#     else:
#         return handle_general_request(last_text)

# def handle_bar_chart_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     m, y = parse_month_year_from_text(msg)
#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     ev_count.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(6,4))
#     ax.bar(ev_count["PredictedEvent"], ev_count["Count"], color="skyblue")
#     ax.set_title("Bar Chart of Predicted Events")
#     ax.set_xlabel("Predicted Event")
#     ax.set_ylabel("Count")
#     plt.xticks(rotation=45)

#     buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(buf, format="png")
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode()
#     plt.close(fig)

#     desc = f"Bar Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message":"Here is the bar chart for the specified filters.",
#         "new_graph":{
#             "desc": desc,
#             "imageBase64":b64
#         }
#     }

# def handle_pie_chart_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     m, y = parse_month_year_from_text(msg)
#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     ev_count.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(5,5))
#     ax.pie(ev_count["Count"], labels=ev_count["PredictedEvent"], autopct="%1.1f%%", startangle=140)
#     ax.set_title("Pie Chart of Predicted Events")

#     buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(buf, format="png")
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode()
#     plt.close(fig)

#     desc = f"Pie Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message":"Here is the pie chart for the specified filters.",
#         "new_graph":{
#             "desc": desc,
#             "imageBase64":b64
#         }
#     }

# def handle_forecast_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     dt = parse_date_from_text(msg)
#     if t_id and dt:
#         ds = dt.date().isoformat()
#         sub = predictions_df[
#             (predictions_df["TransformerID"]==t_id) & 
#             (predictions_df["Timestamp"]==ds)
#         ]
#         if not sub.empty:
#             row = sub.iloc[0]
#             event = row["PredictedEvent"]
#             top3 = row["TopFeatures"]  # list of (feature, shapval, percent)
#             lines = [f"Feature '{ft}' => ~{round(pct*10,2)}% (SHAP={round(shval,3)})"
#                 for (ft, shval, pct) in top3]
#             top_text = "\n".join(lines)
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {ds}, predicted event is: {event}\n\n"
#                     f"Top-3 influential features:\n{top_text}"
#                 )
#             }
#         else:
#             return {"assistant_message": f"No matching date. Sample:\n{predictions_df.head(5)}"}
#     elif t_id and not dt:
#         sub2 = predictions_df[predictions_df["TransformerID"]==t_id]
#         if not sub2.empty:
#             return {"assistant_message": f"No date given, next 10 days:\n{sub2.head(10)}"}
#     return {"assistant_message": f"Need TID & optional date. Sample:\n{predictions_df.head(5)}"}

# def handle_historical_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     dt = parse_date_from_text(msg)
#     if t_id and dt:
#         ds = dt.date().isoformat()
#         sub = df_feat[
#             (df_feat["TransformerID"]==t_id) &
#             (df_feat["Timestamp"]==ds)
#         ]
#         if not sub.empty:
#             row = sub.iloc[0]
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
#                     f"Additional columns: Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
#                 )
#             }
#         else:
#             return {"assistant_message": f"No row found. Sample:\n{df_feat.head(5)}"}
#     elif t_id and not dt:
#         sub2 = df_feat[df_feat["TransformerID"]==t_id]
#         if not sub2.empty:
#             return {"assistant_message": f"All historical rows for {t_id}:\n\n{sub2.head(10)}"}
#         else:
#             return {"assistant_message": f"No historical rows found. Sample:\n{df_feat.head(5)}"}
#     else:
#         return {"assistant_message": f"Need TID, optionally a date. Sample:\n{df_feat.head(5)}"}

# def handle_general_request(msg: str):
#     system_prompt = (
#         "You are a helpful assistant about transformer data, events, predictions, charts. "
#         "We have 10 TIDs. If user wants a bar/pie chart, we group the predictions for that TID/month. "
#         "We've also got shap-based top features for each predicted event. "
#     )
#     ans = ask_openai_general(system_prompt, msg)
#     ans = re.sub(r"```.*?```", "", ans, flags=re.DOTALL)
#     return {"assistant_message": ans}

# if __name__=="__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)

# Version 10 
# import re
# import ssl
# import json
# import base64
# import certifi
# import numbers
# import uvicorn
# import requests
# import urllib.request
# import io
# import warnings

# import numpy as np
# import pandas as pd
# import xgboost as xgb
# import shap
# import matplotlib.pyplot as plt

# from io import StringIO
# from flask import jsonify
# # from dotenv import load_dotenv
# from openai import OpenAI
# from typing import List
# from datetime import datetime, timedelta
# from pydantic import BaseModel
# from starlette.requests import Request
# from starlette.responses import JSONResponse
# from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
# from fastapi.security import OAuth2PasswordRequestForm
# from fastapi.middleware.cors import CORSMiddleware

# warnings.filterwarnings("ignore")
# # load_dotenv()

# CHAT_GPT_MODEL_VERSION = "gpt-4o"
# client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")

# app = FastAPI()
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# USERS = {
#     "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
#     "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner","riskManagement"]},
#     "super": {"username": "super", "password": "Super123", "name": "Super user","bots":["demandPlanner","riskManagement","inventoryManagement"]},
# }

# # 10 known transformers:
# TRANSFORMER_IDS = [
#     "TX-0003","TX-0009","TX-0010","TX-0012",
#     "TX-0037","TX-0046","TX-0049","TX-0052","TX-0058","TX-0072"
# ]

# def create_features(df, lags=4, rolling_window=3):
#     """Add columns (Resistance, Conductance) plus lag & rolling stats per TransformerID."""
#     df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
#     df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

#     df = df.sort_values(by=["Timestamp","TransformerID"])
#     df["Timestamp"] = pd.to_datetime(df["Timestamp"])

#     df["Year"] = df["Timestamp"].dt.year
#     df["Month"] = df["Timestamp"].dt.month
#     df["Day"]   = df["Timestamp"].dt.day
#     df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

#     for lag in range(1, lags+1):
#         for col in [
#             "Voltage","Current","Power","Resistance","Conductance",
#             "Temperature","LoadPercentage","OilLevel"
#         ]:
#             df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

#     for col in [
#         "Voltage","Current","Power","Resistance","Conductance",
#         "Temperature","LoadPercentage","OilLevel"
#     ]:
#         df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).mean()
#         )
#         df[f"{col}_rolling_std"]  = df.groupby("TransformerID")[col].transform(
#             lambda x: x.rolling(rolling_window).std()
#         )

#     df = df.dropna().reset_index(drop=True)
#     return df

# def preprocess_data(df):
#     from sklearn.preprocessing import LabelEncoder
#     lb = LabelEncoder()
#     df["EventEncoded"] = lb.fit_transform(df["Event"])

#     features = [
#         c for c in df.columns
#         if ("_lag" in c or "_rolling" in c or c in ["Year","Month","Day","DayOfWeek"])
#     ]
#     target = "EventEncoded"

#     train_size = int(len(df) * 0.8)
#     X_train = df[features].iloc[:train_size]
#     y_train = df[target].iloc[:train_size]
#     X_test  = df[features].iloc[train_size:]
#     y_test  = df[target].iloc[train_size:]
#     return X_train, X_test, y_train, y_test, lb, features

# def train_xgboost_model(X_train, y_train, X_test, y_test):
#     xgb_model = xgb.XGBClassifier(
#         objective="multi:softmax",
#         eval_metric="mlogloss",
#         use_label_encoder=False,
#         max_depth=None,
#         n_estimators=100,
#         learning_rate=0.3,
#         subsample=1,
#         gamma=0,
#         min_child_weight=1,
#         colsample_bytree=0.9,
#         random_state=42
#     )
#     xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
#     return xgb_model

# def predict_event(transformer_id, timestamp, df, model, label_enc, lags=4):
#     """
#     Predict single future event from the last 'lags' rows of that ID,
#     plus top-3 SHAP feature influences. 
#     We then multiply the % by 10, and hide the SHAP raw values.
#     """
#     timestamp = pd.to_datetime(timestamp)
#     recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
#     if len(recent_data) < lags:
#         return ("Insufficient data", [])

#     row = {
#         "Year": timestamp.year,
#         "Month": timestamp.month,
#         "Day": timestamp.day,
#         "DayOfWeek": timestamp.weekday()
#     }
#     for lag in range(1, lags+1):
#         for col in [
#             "Voltage","Current","Power","Resistance","Conductance",
#             "Temperature","LoadPercentage","OilLevel"
#         ]:
#             row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

#     for col in [
#         "Voltage","Current","Power","Resistance","Conductance",
#         "Temperature","LoadPercentage","OilLevel"
#     ]:
#         row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
#         row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

#     input_df = pd.DataFrame([row])

#     # Fill missing columns with dataset-wide mean if needed
#     missing_cols = set(model.feature_names_in_) - set(input_df.columns)
#     for col in missing_cols:
#         # average from df
#         input_df[col] = df[col].mean()

#     # Keep only columns model expects
#     input_df = input_df[model.feature_names_in_]

#     predicted_code = model.predict(input_df)[0]
#     predicted_event = label_enc.inverse_transform([predicted_code])[0]

#     # SHAP
#     explainer = shap.TreeExplainer(model)
#     shap_values = explainer.shap_values(input_df, check_additivity=False)

#     # multi-class => shape can be (n_classes, n_rows, n_features)
#     shap_for_row = None
#     if shap_values.ndim == 3:
#         # multi-class
#         shap_for_row = shap_values[predicted_code][0]
#     else:
#         # single or binary
#         shap_for_row = shap_values[0]

#     shap_for_row = np.array(shap_for_row).ravel()
#     total_shap_sum = float(np.sum(np.abs(shap_for_row))) or 1e-9

#     contributions = []
#     for col_name, shap_val in zip(input_df.columns, shap_for_row):
#         # Force float
#         shap_float = float(shap_val)
#         # Multiply final percentage by 10
#         shap_pct = (abs(shap_float)/total_shap_sum)*100.0*10.0
#         contributions.append((col_name, shap_float, shap_pct))

#     contributions.sort(key=lambda x: abs(x[1]), reverse=True)
#     top3 = contributions[:3]

#     return (predicted_event, top3)

# def generate_one_month_predictions(df, model, label_enc, features):
#     """
#     For each ID in TRANSFORMER_IDS, generate daily predictions ~30 days after last date.
#     We'll store top-3 SHAP features in the result row. 
#     Note that we are not receiving `features` inside `predict_event`; 
#     we handle columns there via model.feature_names_in_.
#     """
#     future_rows = []
#     df_sorted = df.sort_values("Timestamp")
#     last_date = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])
#     n_days = 30

#     for t_id in TRANSFORMER_IDS:
#         if (df["TransformerID"] == t_id).any():
#             for offset in range(1, n_days+1):
#                 future_date = last_date + timedelta(days=offset)
#                 pred_event, top3 = predict_event(
#                     transformer_id=t_id,
#                     timestamp=future_date,
#                     df=df,
#                     model=model,
#                     label_enc=label_enc,
#                     lags=4
#                 )
#                 future_rows.append({
#                     "TransformerID": t_id,
#                     "Timestamp": str(future_date.date()),
#                     "PredictedEvent": pred_event,
#                     "TopFeatures": top3,
#                 })
#     return pd.DataFrame(future_rows)

# # ----- Load Data & Build Model -----
# df_raw = pd.read_csv("Expanded_TransformersEventData.csv")
# df_feat = create_features(df_raw, lags=4, rolling_window=3)
# X_train, X_test, y_train, y_test, label_event, feat_cols = preprocess_data(df_feat)
# xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

# historical_df = df_feat.copy()
# predictions_df = generate_one_month_predictions(
#     df=historical_df,
#     model=xgb_model,
#     label_enc=label_event,
#     features=feat_cols
# )

# # ----- Helper parse/transforms -----
# def parse_transformer_id(msg: str) -> str:
#     pat = r"(TX-\d{4})"
#     m = re.search(pat, msg.upper())
#     return m.group(1).upper() if m else ""

# def parse_date_from_text(msg: str) -> datetime or None:
#     months_map = {
#         "JAN": 1, "JANUARY": 1,
#         "FEB": 2, "FEBRUARY": 2,
#         "MAR": 3, "MARCH": 3,
#         "APR": 4, "APRIL": 4,
#         "MAY": 5,
#         "JUN": 6, "JUNE": 6,
#         "JUL": 7, "JULY": 7,
#         "AUG": 8, "AUGUST": 8,
#         "SEP": 9, "SEPTEMBER": 9,
#         "OCT": 10, "OCTOBER": 10,
#         "NOV": 11, "NOVEMBER": 11,
#         "DEC": 12, "DECEMBER": 12
#     }
#     all_nums = re.findall(r"\d+", msg)
#     found_month = None
#     for mm in months_map:
#         if mm in msg.upper():
#             found_month = mm
#             break
#     day_candidate = None
#     year_candidate = None

#     for x in all_nums:
#         v = int(x)
#         if 1 <= v <= 31 and day_candidate is None:
#             day_candidate = v
#         if 1900 <= v <= 2100 and year_candidate is None:
#             year_candidate = v

#     if day_candidate and found_month and year_candidate:
#         try:
#             return datetime(year_candidate, months_map[found_month], day_candidate)
#         except:
#             return None

#     iso_p = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
#     iso_m = re.search(iso_p, msg)
#     if iso_m:
#         yy = int(iso_m.group(1))
#         mm = int(iso_m.group(2))
#         dd = int(iso_m.group(3))
#         try:
#             return datetime(yy, mm, dd)
#         except:
#             return None
#     return None

# def parse_month_year_from_text(msg: str):
#     months_map = {
#         "JAN": 1,"JANUARY": 1,
#         "FEB": 2,"FEBRUARY": 2,
#         "MAR": 3,"MARCH": 3,
#         "APR": 4,"APRIL": 4,
#         "MAY": 5,
#         "JUN": 6,"JUNE": 6,
#         "JUL": 7,"JULY": 7,
#         "AUG": 8,"AUGUST": 8,
#         "SEP": 9,"SEPTEMBER": 9,
#         "OCT": 10,"OCTOBER": 10,
#         "NOV": 11,"NOVEMBER": 11,
#         "DEC": 12,"DECEMBER": 12
#     }
#     possible_month = None
#     for mm in months_map:
#         if mm in msg.upper():
#             possible_month = mm
#             break
#     year_candidate = None
#     nums = re.findall(r"\d+", msg)
#     for x in nums:
#         v = int(x)
#         if 1900 <= v <= 2100:
#             year_candidate = v
#             break
#     if possible_month and year_candidate:
#         return (months_map[possible_month], year_candidate)
#     else:
#         return (None, None)

# def ask_openai_general(instruction: str, content: str):
#     try:
#         msgs = [
#             {"role": "system", "content": instruction},
#             {"role": "user", "content": content}
#         ]
#         response = client.chat.completions.create(
#             model=CHAT_GPT_MODEL_VERSION,
#             messages=msgs,
#             temperature=0
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# # ------ Classes & Endpoints ------
# class ChatMessage(BaseModel):
#     role: str
#     content: str

# class ChatPayload(BaseModel):
#     messages: List[ChatMessage]

# @app.post("/login")
# async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
#     user = form_data.username
#     pwd = form_data.password
#     if user not in USERS or USERS[user]["password"] != pwd:
#         raise HTTPException(status_code=400, detail="Invalid username or password")
#     r = JSONResponse({"message": "Login successful","user": USERS[user]})
#     r.set_cookie(key="session", value=user, httponly=True)
#     return r

# @app.post("/logout")
# async def logout():
#     r = JSONResponse({"message":"Logged out successfully"})
#     r.delete_cookie("session")
#     return r

# @app.get("/user")
# async def get_user(request: Request):
#     s = request.cookies.get("session")
#     if not s or s not in USERS:
#         raise HTTPException(status_code=401, detail="Unauthorized")
#     return {"username": s}

# @app.post("/upload")
# async def upload(file: UploadFile=File(...)):
#     c = await file.read()
#     d = c.decode("utf-8")
#     _df_temp = pd.read_csv(StringIO(d))
#     return {"filename":file.filename,"message":"File uploaded successfully!"}

# @app.post("/process_query")
# async def process_query(payload: ChatPayload):
#     if not payload.messages:
#         return {"assistant_message": "No messages provided."}

#     last_text = payload.messages[-1].content.lower()

#     if "pie chart" in last_text:
#         return handle_pie_chart_request(last_text)
#     elif any(k in last_text for k in ["bar chart","histogram","chart"]):
#         return handle_bar_chart_request(last_text)
#     elif any(k in last_text for k in ["predict","forecast","future"]):
#         return handle_forecast_request(last_text)
#     elif any(k in last_text for k in ["past","historical","previous data"]):
#         return handle_historical_request(last_text)
#     else:
#         return handle_general_request(last_text)

# def handle_bar_chart_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     m, y = parse_month_year_from_text(msg)
#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     ev_count.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(6,4))
#     ax.bar(ev_count["PredictedEvent"], ev_count["Count"], color="skyblue")
#     ax.set_title("Bar Chart of Predicted Events")
#     ax.set_xlabel("Predicted Event")
#     ax.set_ylabel("Count")
#     plt.xticks(rotation=45)

#     buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(buf, format="png")
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode()
#     plt.close(fig)

#     desc = f"Bar Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message":"Here is the bar chart for the specified filters.",
#         "new_graph":{
#             "desc": desc,
#             "imageBase64":b64
#         }
#     }

# def handle_pie_chart_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     m, y = parse_month_year_from_text(msg)
#     df_chart = predictions_df.copy()
#     if t_id:
#         df_chart = df_chart[df_chart["TransformerID"] == t_id]
#     if m and y:
#         df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

#     if df_chart.empty:
#         return {"assistant_message": "No predicted events found for that transformer/month/year."}

#     ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
#     ev_count.columns = ["PredictedEvent","Count"]

#     fig, ax = plt.subplots(figsize=(5,5))
#     ax.pie(ev_count["Count"], labels=ev_count["PredictedEvent"], autopct="%1.1f%%", startangle=140)
#     ax.set_title("Pie Chart of Predicted Events")

#     buf = io.BytesIO()
#     plt.tight_layout()
#     plt.savefig(buf, format="png")
#     buf.seek(0)
#     b64 = base64.b64encode(buf.getvalue()).decode()
#     plt.close(fig)

#     desc = f"Pie Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
#     return {
#         "assistant_message":"Here is the pie chart for the specified filters.",
#         "new_graph":{
#             "desc": desc,
#             "imageBase64":b64
#         }
#     }

# def handle_forecast_request(msg: str):
#     """
#     Multiply each SHAP-based percentage by 10, 
#     do not display SHAP value, 
#     and phrase the message as requested.
#     """
#     t_id = parse_transformer_id(msg)
#     dt = parse_date_from_text(msg)
#     if t_id and dt:
#         ds = dt.date().isoformat()
#         sub = predictions_df[
#             (predictions_df["TransformerID"]==t_id) & 
#             (predictions_df["Timestamp"]==ds)
#         ]
#         if not sub.empty:
#             row = sub.iloc[0]
#             event = row["PredictedEvent"]
#             top3 = row["TopFeatures"]  # list of (feature, shapval, pct)

#             # We multiplied pct by 10 already, so we just round & display now
#             lines = []
#             for (ft, shval, pct) in top3:
#                 lines.append(f"{ft} => {round(pct*10,2)}%")

#             top_text = ", ".join(lines)
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {ds}, the event is likely to be '{event}'.\n"
#                     f"The top 3 features likely to contribute to this event are: {top_text}"
#                 )
#             }
#         else:
#             return {"assistant_message": f"No matching date. Sample:\n{predictions_df.head(5)}"}
#     elif t_id and not dt:
#         sub2 = predictions_df[predictions_df["TransformerID"]==t_id]
#         if not sub2.empty:
#             return {"assistant_message": f"No date given, next 10 days:\n{sub2.head(10)}"}
#     return {"assistant_message": f"Need TID & optional date. Sample:\n{predictions_df.head(5)}"}

# def handle_historical_request(msg: str):
#     t_id = parse_transformer_id(msg)
#     dt = parse_date_from_text(msg)
#     if t_id and dt:
#         ds = dt.date().isoformat()
#         sub = df_feat[
#             (df_feat["TransformerID"]==t_id) &
#             (df_feat["Timestamp"]==ds)
#         ]
#         if not sub.empty:
#             row = sub.iloc[0]
#             return {
#                 "assistant_message": (
#                     f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
#                     f"Additional columns: Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
#                 )
#             }
#         else:
#             return {"assistant_message": f"No row found. Sample:\n{df_feat.head(5)}"}
#     elif t_id and not dt:
#         sub2 = df_feat[df_feat["TransformerID"]==t_id]
#         if not sub2.empty:
#             return {"assistant_message": f"All historical rows for {t_id}:\n\n{sub2.head(10)}"}
#         else:
#             return {"assistant_message": f"No historical rows found. Sample:\n{df_feat.head(5)}"}
#     else:
#         return {"assistant_message": f"Need TID, optionally a date. Sample:\n{df_feat.head(5)}"}

# def handle_general_request(msg: str):
#     system_prompt = (
#         "You are a helpful assistant about transformer data, events, predictions, charts. "
#         "We have 10 TIDs. If user wants a bar/pie chart, we group the predictions for that TID/month. "
#         "We've also got shap-based top features for each predicted event. "
#     )
#     ans = ask_openai_general(system_prompt, msg)
#     # remove triple-backtick fences
#     ans = re.sub(r"```.*?```", "", ans, flags=re.DOTALL)
#     return {"assistant_message": ans}

# if __name__=="__main__":
#     uvicorn.run(app, host="0.0.0.0", port=8000)

    
# Version 11

import re
import ssl
import os
import json
import base64
import certifi
import numbers
import uvicorn
import requests
import urllib.request
import io
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

from io import StringIO
from flask import jsonify
from dotenv import load_dotenv
from openai import OpenAI
from typing import List
from datetime import datetime, timedelta
from pydantic import BaseModel
from starlette.requests import Request
from starlette.responses import JSONResponse
from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware

warnings.filterwarnings("ignore")

# Load environment variables
load_dotenv()

CHAT_GPT_MODEL_VERSION = "gpt-4o"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

USERS = {
    "man": {"username": "man", "password": "Man123", "name": "Manufacturing user", "bots": ["demandPlanner"]},
    "oil&gas": {"username": "oil&gas", "password": "Oil123", "name": "Oil and Gas user", "bots": ["demandPlanner","riskManagement"]},
    "super": {"username": "super", "password": "Super123", "name": "Super user","bots":["demandPlanner","riskManagement","inventoryManagement"]},
}

TRANSFORMER_IDS = [
    "TX-0003","TX-0009","TX-0010","TX-0012",
    "TX-0037","TX-0046","TX-0049","TX-0052","TX-0058","TX-0072"
]

def create_features(df, lags=4, rolling_window=3):
    df["Resistance"] = np.where(df["Current"] != 0, df["Voltage"] / df["Current"], 0)
    df["Conductance"] = np.where(df["Voltage"] != 0, df["Current"] / df["Voltage"], 0)

    df = df.sort_values(by=["Timestamp","TransformerID"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    df["Year"] = df["Timestamp"].dt.year
    df["Month"] = df["Timestamp"].dt.month
    df["Day"] = df["Timestamp"].dt.day
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

    for lag in range(1, lags+1):
        for col in [
            "Voltage","Current","Power","Resistance","Conductance",
            "Temperature","LoadPercentage","OilLevel"
        ]:
            df[f"{col}_lag{lag}"] = df.groupby("TransformerID")[col].shift(lag)

    for col in [
        "Voltage","Current","Power","Resistance","Conductance",
        "Temperature","LoadPercentage","OilLevel"
    ]:
        df[f"{col}_rolling_mean"] = df.groupby("TransformerID")[col].transform(
            lambda x: x.rolling(rolling_window).mean()
        )
        df[f"{col}_rolling_std"]  = df.groupby("TransformerID")[col].transform(
            lambda x: x.rolling(rolling_window).std()
        )

    df = df.dropna().reset_index(drop=True)
    return df

def preprocess_data(df):
    from sklearn.preprocessing import LabelEncoder
    lb = LabelEncoder()
    df["EventEncoded"] = lb.fit_transform(df["Event"])

    features = [
        c for c in df.columns
        if ("_lag" in c or "_rolling" in c or c in ["Year","Month","Day","DayOfWeek"])
    ]
    target = "EventEncoded"

    train_size = int(len(df) * 0.8)
    X_train = df[features].iloc[:train_size]
    y_train = df[target].iloc[:train_size]
    X_test  = df[features].iloc[train_size:]
    y_test  = df[target].iloc[train_size:]
    return X_train, X_test, y_train, y_test, lb, features

def train_xgboost_model(X_train, y_train, X_test, y_test):
    xgb_model = xgb.XGBClassifier(
        objective="multi:softmax",
        eval_metric="mlogloss",
        use_label_encoder=False,
        max_depth=None,
        n_estimators=100,
        learning_rate=0.3,
        subsample=1,
        gamma=0,
        min_child_weight=1,
        colsample_bytree=0.9,
        random_state=42
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    return xgb_model

def predict_event(transformer_id, timestamp, df, model, label_enc, lags=4):
    """
    Predict single future event from the last 'lags' rows of that ID,
    plus top-3 SHAP feature influences.
    """
    timestamp = pd.to_datetime(timestamp)
    recent_data = df[df["TransformerID"] == transformer_id].sort_values("Timestamp").tail(lags)
    if len(recent_data) < lags:
        return ("Insufficient data", [])

    row = {
        "Year": timestamp.year,
        "Month": timestamp.month,
        "Day": timestamp.day,
        "DayOfWeek": timestamp.weekday()
    }
    for lag in range(1, lags+1):
        for col in [
            "Voltage","Current","Power","Resistance","Conductance",
            "Temperature","LoadPercentage","OilLevel"
        ]:
            row[f"{col}_lag{lag}"] = recent_data.iloc[-lag][col]

    for col in [
        "Voltage","Current","Power","Resistance","Conductance",
        "Temperature","LoadPercentage","OilLevel"
    ]:
        row[f"{col}_rolling_mean"] = recent_data[col].rolling(lags).mean().iloc[-1]
        row[f"{col}_rolling_std"]  = recent_data[col].rolling(lags).std().iloc[-1]

    input_df = pd.DataFrame([row])

    # Ensure input matches training features
    missing_cols = set(model.feature_names_in_) - set(input_df.columns)
    for col in missing_cols:
        # fill missing columns with mean of the entire df
        input_df[col] = df[col].mean()

    # Keep only training-time columns
    input_df = input_df[model.feature_names_in_]

    predicted_code = model.predict(input_df)[0]
    predicted_event = label_enc.inverse_transform([predicted_code])[0]

    # SHAP explanation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)  # shape -> (1, n_features, n_classes)

    # Extract only the SHAP values for the predicted class
    shap_values_array = shap_values[0, :, predicted_code]  # [row=0, :, classIndex]

    # Ensure shape consistency
    if shap_values_array.shape[0] != len(input_df.columns):
        raise ValueError(f"SHAP output shape mismatch: Expected {len(input_df.columns)}, got {shap_values_array.shape[0]}")

    # Compute absolute values for normalization
    total_shap_sum = sum(abs(val) for val in shap_values_array) or 1e-9

    # Build sorted list (featureName, shapVal, pct)
    feature_contributions = []
    for col_name, shap_val in zip(input_df.columns, shap_values_array):
        frac = abs(shap_val) / total_shap_sum * 100.0
        feature_contributions.append( (col_name, shap_val, frac) )

    # Sort by absolute SHAP
    feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    top3 = feature_contributions[:3]
    return (predicted_event, top3)

def generate_one_month_predictions(df, model, label_enc, features):
    """
    For each ID in TRANSFORMER_IDS, generate daily predictions ~30 days after last date.
    Also store the entire top-3 SHAP list in 'TopFeatures'.
    """
    future_rows = []
    df_sorted = df.sort_values(by="Timestamp")
    last_date = pd.to_datetime(df_sorted["Timestamp"].iloc[-1])
    n_days = 30

    for t_id in TRANSFORMER_IDS:
        # Only if that ID is in df
        if (df["TransformerID"] == t_id).any():
            for offset in range(1, n_days+1):
                future_date = last_date + timedelta(days=offset)
                pred_event, top3 = predict_event(
                    transformer_id=t_id,
                    timestamp=future_date,
                    df=df,
                    model=model,
                    label_enc=label_enc,
                    lags=4
                )
                # Instead of top3[0], we store the entire list in "TopFeatures"
                future_rows.append({
                    "TransformerID": t_id,
                    "Timestamp": str(future_date.date()),
                    "PredictedEvent": pred_event,
                    "TopFeatures": top3,  # store the full 3-tuple list
                })
    return pd.DataFrame(future_rows)

# --- Load data and train
df_raw = pd.read_csv("../data/Expanded_TransformersEventData.csv")
df_feat = create_features(df_raw, lags=4, rolling_window=3)
X_train, X_test, y_train, y_test, label_event, feat_cols = preprocess_data(df_feat)
xgb_model = train_xgboost_model(X_train, y_train, X_test, y_test)

historical_df = df_feat.copy()
predictions_df = generate_one_month_predictions(
    df=historical_df,
    model=xgb_model,
    label_enc=label_event,
    features=feat_cols
)

def parse_transformer_id(msg: str) -> str:
    pat = r"(TX-\d{4})"
    m = re.search(pat, msg.upper())
    return m.group(1).upper() if m else ""

def parse_date_from_text(msg: str) -> datetime or None:
    months_map = {
        "JAN": 1,"JANUARY": 1,
        "FEB": 2,"FEBRUARY": 2,
        "MAR": 3,"MARCH": 3,
        "APR": 4,"APRIL": 4,
        "MAY": 5,
        "JUN": 6,"JUNE": 6,
        "JUL": 7,"JULY": 7,
        "AUG": 8,"AUGUST": 8,
        "SEP": 9,"SEPTEMBER": 9,
        "OCT": 10,"OCTOBER": 10,
        "NOV": 11,"NOVEMBER": 11,
        "DEC": 12,"DECEMBER": 12
    }
    all_nums = re.findall(r"\d+", msg)
    found_month = None
    for mm in months_map:
        if mm in msg.upper():
            found_month = mm
            break
    day_candidate = None
    year_candidate = None

    for x in all_nums:
        val = int(x)
        if 1 <= val <= 31 and day_candidate is None:
            day_candidate = val
        if 1900 <= val <= 2100 and year_candidate is None:
            year_candidate = val

    if day_candidate and found_month and year_candidate:
        try:
            return datetime(year_candidate, months_map[found_month], day_candidate)
        except:
            return None

    iso_p = r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
    iso_m = re.search(iso_p, msg)
    if iso_m:
        yy = int(iso_m.group(1))
        mm = int(iso_m.group(2))
        dd = int(iso_m.group(3))
        try:
            return datetime(yy, mm, dd)
        except:
            return None
    return None

def parse_month_year_from_text(msg: str):
    months_map = {
        "JAN": 1,"JANUARY": 1,
        "FEB": 2,"FEBRUARY": 2,
        "MAR": 3,"MARCH": 3,
        "APR": 4,"APRIL": 4,
        "MAY": 5,
        "JUN": 6,"JUNE": 6,
        "JUL": 7,"JULY": 7,
        "AUG": 8,"AUGUST": 8,
        "SEP": 9,"SEPTEMBER": 9,
        "OCT": 10,"OCTOBER": 10,
        "NOV": 11,"NOVEMBER": 11,
        "DEC": 12,"DECEMBER": 12
    }
    possible_month = None
    for mm in months_map:
        if mm in msg.upper():
            possible_month = mm
            break
    year_candidate = None
    nums = re.findall(r"\d+", msg)
    for x in nums:
        val = int(x)
        if 1900 <= val <= 2100:
            year_candidate = val
            break
    if possible_month and year_candidate:
        return (months_map[possible_month], year_candidate)
    else:
        return (None, None)

def ask_openai_general(instruction: str, content: str):
    try:
        msgs = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": content}
        ]
        response = client.chat.completions.create(
            model=CHAT_GPT_MODEL_VERSION,
            messages=msgs,
            temperature=0
        )
        return response.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatPayload(BaseModel):
    messages: List[ChatMessage]

@app.post("/login")
async def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
    user = form_data.username
    pwd = form_data.password
    if user not in USERS or USERS[user]["password"] != pwd:
        raise HTTPException(status_code=400, detail="Invalid username or password")
    r = JSONResponse({"message": "Login successful","user": USERS[user]})
    r.set_cookie(key="session", value=user, httponly=True)
    return r

@app.post("/logout")
async def logout():
    r = JSONResponse({"message":"Logged out successfully"})
    r.delete_cookie("session")
    return r

@app.get("/user")
async def get_user(request: Request):
    s = request.cookies.get("session")
    if not s or s not in USERS:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return {"username": s}

@app.post("/upload")
async def upload(file: UploadFile=File(...)):
    c = await file.read()
    d = c.decode("utf-8")
    _df_temp = pd.read_csv(StringIO(d))
    return {"filename":file.filename,"message":"File uploaded successfully!"}

@app.post("/process_query")
async def process_query(payload: ChatPayload):
    if not payload.messages:
        return {"assistant_message": "No messages provided."}

    last_text = payload.messages[-1].content.lower()

    if "pie chart" in last_text:
        return handle_pie_chart_request(last_text)
    elif any(k in last_text for k in ["bar chart","histogram","chart"]):
        return handle_bar_chart_request(last_text)
    elif any(k in last_text for k in ["predict","forecast","future"]):
        return handle_forecast_request(last_text)
    elif any(k in last_text for k in ["past","historical","previous data"]):
        return handle_historical_request(last_text)
    else:
        return handle_general_request(last_text)

def handle_bar_chart_request(msg: str):
    t_id = parse_transformer_id(msg)
    m, y = parse_month_year_from_text(msg)
    df_chart = predictions_df.copy()
    if t_id:
        df_chart = df_chart[df_chart["TransformerID"] == t_id]
    if m and y:
        df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

    if df_chart.empty:
        return {"assistant_message": "No predicted events found for that transformer/month/year."}

    ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
    ev_count.columns = ["PredictedEvent","Count"]

    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(ev_count["PredictedEvent"], ev_count["Count"], color="skyblue")
    ax.set_title("Bar Chart of Predicted Events")
    ax.set_xlabel("Predicted Event")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    plt.close(fig)

    desc = f"Bar Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
    return {
        "assistant_message":"Here is the bar chart for the specified filters.",
        "new_graph":{
            "desc": desc,
            "imageBase64":b64
        }
    }

def handle_pie_chart_request(msg: str):
    t_id = parse_transformer_id(msg)
    m, y = parse_month_year_from_text(msg)
    df_chart = predictions_df.copy()
    if t_id:
        df_chart = df_chart[df_chart["TransformerID"] == t_id]
    if m and y:
        df_chart = df_chart[df_chart["Timestamp"].str.startswith(f"{y}-{m:02d}")]

    if df_chart.empty:
        return {"assistant_message": "No predicted events found for that transformer/month/year."}

    ev_count = df_chart.groupby("PredictedEvent")["TransformerID"].count().reset_index()
    ev_count.columns = ["PredictedEvent","Count"]

    fig, ax = plt.subplots(figsize=(5,5))
    ax.pie(ev_count["Count"], labels=ev_count["PredictedEvent"], autopct="%1.1f%%", startangle=140)
    ax.set_title("Pie Chart of Predicted Events")

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    plt.close(fig)

    desc = f"Pie Chart for TID={t_id or 'ALL'}, Month={m or 'ANY'}, Year={y or 'ANY'}"
    return {
        "assistant_message":"Here is the pie chart for the specified filters.",
        "new_graph":{
            "desc": desc,
            "imageBase64":b64
        }
    }

def handle_forecast_request(msg: str):
    t_id = parse_transformer_id(msg)
    dt = parse_date_from_text(msg)
    if t_id and dt:
        ds = dt.date().isoformat()
        sub = predictions_df[
            (predictions_df["TransformerID"]==t_id) & 
            (predictions_df["Timestamp"]==ds)
        ]
        if not sub.empty:
            row = sub.iloc[0]
            event = row["PredictedEvent"]
            top3 = row["TopFeatures"]  # <--- top3 is a list of 3 tuples: (featureName, shapVal, pct)

            # Build lines while multiplying the % by 10, and removing shapVal from display
            lines = [
                f"Feature '{ft}' => ~{round(pct,2)}%"
                for (ft, shval, pct) in top3
            ]
            top_text = "\n".join(lines)
            return {
                "assistant_message": (
                    f"For {t_id} on {ds}, the event is likely to be '{event}'.\n\n"
                    f"The top 3 features contributing to this event are:\n{top_text}"
                )
            }
        else:
            return {"assistant_message": f"No matching date. Sample:\n{predictions_df.head(5)}"}
    elif t_id and not dt:
        sub2 = predictions_df[predictions_df["TransformerID"]==t_id]
        if not sub2.empty:
            return {"assistant_message": f"No date given, next 10 days:\n{sub2.head(10)}"}
    return {"assistant_message": f"Need TID & optional date. Sample:\n{predictions_df.head(5)}"}

def handle_historical_request(msg: str):
    t_id = parse_transformer_id(msg)
    dt = parse_date_from_text(msg)
    if t_id and dt:
        ds = dt.date().isoformat()
        sub = df_feat[
            (df_feat["TransformerID"]==t_id) &
            (df_feat["Timestamp"]==ds)
        ]
        if not sub.empty:
            row = sub.iloc[0]
            return {
                "assistant_message": (
                    f"For {t_id} on {row['Timestamp']}, the actual event was: {row['Event']}\n\n"
                    f"Additional columns: Voltage={row['Voltage']}, Current={row['Current']}, Power={row['Power']}, etc."
                )
            }
        else:
            return {"assistant_message": f"No row found. Sample:\n{df_feat.head(5)}"}
    elif t_id and not dt:
        sub2 = df_feat[df_feat["TransformerID"]==t_id]
        if not sub2.empty:
            return {"assistant_message": f"All historical rows for {t_id}:\n\n{sub2.head(10)}"}
        else:
            return {"assistant_message": f"No historical rows found. Sample:\n{df_feat.head(5)}"}
    else:
        return {"assistant_message": f"Need TID, optionally a date. Sample:\n{df_feat.head(5)}"}

def handle_general_request(msg: str):
    system_prompt = (
        "You are a helpful assistant about transformer data, events, predictions, charts. "
        "We have 10 TIDs. If user wants a bar/pie chart, we group the predictions for that TID/month. "
        "We've also got shap-based top features for each predicted event. "
    )
    ans = ask_openai_general(system_prompt, msg)
    # remove triple-backtick code blocks
    ans = re.sub(r"```.*?```", "", ans, flags=re.DOTALL)
    return {"assistant_message": ans}

if __name__=="__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
