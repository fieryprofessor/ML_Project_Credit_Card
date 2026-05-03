import axios from "axios";

const API_BASE_URL = "http://127.0.0.1:5000/api";

export const getAnalytics = async () => {
  const response = await axios.get(`${API_BASE_URL}/analytics`);
  return response.data;
};

export const predictFraud = async (payload) => {
  const response = await axios.post(`${API_BASE_URL}/predict`, payload);
  return response.data;
};
