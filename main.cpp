#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <random>
#include <chrono>
#include <thread>
#include <curl/curl.h>

using namespace std;

const string SUPABASE_URL = getenv("SUPABASE_URL") ? getenv("SUPABASE_URL") : "";
const string SUPABASE_KEY = getenv("SUPABASE_SERVICE_KEY") ? getenv("SUPABASE_SERVICE_KEY") : "";

const int INPUT_SIZE = 768;
const int HIDDEN_SIZE = 128;
const double LEARNING_RATE = 0.005;
const string MODEL_FILE = "chess_ai_weights.bin";

struct TrainingSample {
    long long slotId;
    string fen;
    double score;
};

size_t WriteCallback(void* contents, size_t size, size_t nmemb, string* userp) {
    userp->append((char*)contents, size * nmemb);
    return size * nmemb;
}

void bulkUpsertToSupabase(const vector<TrainingSample>& batch) {
    if (batch.empty() || SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return;
    CURL* curl = curl_easy_init();
    if (!curl) return;

    string url = SUPABASE_URL + "/rest/v1/chess_training_buffer";
    stringstream json;
    json << "[";
    for (size_t i = 0; i < batch.size(); ++i) {
        json << "{\"slot_id\":" << batch[i].slotId
             << ",\"fen\":\"" << batch[i].fen
             << "\",\"score\":" << batch[i].score << "}";
        if (i < batch.size() - 1) json << ",";
    }
    json << "]";
    string jsonStr = json.str();

    string response;
    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, ("Authorization: Bearer " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Prefer: resolution=merge-duplicates");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, jsonStr.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);

    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    
    if (res == CURLE_OK && (httpCode == 200 || httpCode == 201)) {
        cout << "[DB] Synced " << batch.size() << " record(s) to Supabase!" << endl;
    } else {
        cout << "[DB Error] HTTP: " << httpCode << " | " << response << endl;
    }

    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

void uploadWeightsToSupabase(const string& localFilePath) {
    if (SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return;
    ifstream file(localFilePath, ios::binary);
    if (!file) return;
    string fileContent((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
    file.close();

    CURL* curl = curl_easy_init();
    if (!curl) return;

    string url = SUPABASE_URL + "/storage/v1/object/ai-models/chess_ai_weights.bin";
    string response;
    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, ("Authorization: Bearer " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, "Content-Type: application/octet-stream");
    headers = curl_slist_append(headers, "x-upsert: true");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, "POST");
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, fileContent.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, fileContent.size());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);

    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    if (res == CURLE_OK && (httpCode == 200 || httpCode == 201)) {
        cout << "[Storage] Weights synced to Supabase!" << endl;
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

bool downloadWeightsFromSupabase(const string& localFilePath) {
    if (SUPABASE_URL.empty() || SUPABASE_KEY.empty()) return false;
    CURL* curl = curl_easy_init();
    if (!curl) return false;

    string url = SUPABASE_URL + "/storage/v1/object/ai-models/chess_ai_weights.bin";
    string responseData;
    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, ("apikey: " + SUPABASE_KEY).c_str());
    headers = curl_slist_append(headers, ("Authorization: Bearer " + SUPABASE_KEY).c_str());

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &responseData);

    CURLcode res = curl_easy_perform(curl);
    long httpCode = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &httpCode);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res == CURLE_OK && httpCode == 200) {
        ofstream out(localFilePath, ios::binary);
        out.write(responseData.data(), responseData.size());
        out.close();
        cout << "[Storage] Loaded previous weights!" << endl;
        return true;
    }
    return false;
}

class ChessAI {
private:
    vector<vector<double>> weightsInputHidden;
    vector<double> weightsHiddenOutput;
    vector<double> hiddenBias;
    double outputBias;

public:
    ChessAI() {
        weightsInputHidden.resize(INPUT_SIZE, vector<double>(HIDDEN_SIZE));
        weightsHiddenOutput.resize(HIDDEN_SIZE);
        hiddenBias.resize(HIDDEN_SIZE, 0.0);
        outputBias = 0.0;

        if (!downloadWeightsFromSupabase(MODEL_FILE) || !loadModel(MODEL_FILE)) {
            cout << "[AI] Initializing new random brain..." << endl;
            random_device rd;
            mt19937 gen(rd());
            uniform_real_distribution<> dis(-0.1, 0.1);
            for (int i = 0; i < INPUT_SIZE; ++i)
                for (int j = 0; j < HIDDEN_SIZE; ++j)
                    weightsInputHidden[i][j] = dis(gen);
            for (int j = 0; j < HIDDEN_SIZE; ++j)
                weightsHiddenOutput[j] = dis(gen);
        }
    }

    void saveModel(const string& filename) {
        ofstream out(filename, ios::binary);
        if (!out) return;
        for (int i = 0; i < INPUT_SIZE; ++i)
            out.write(reinterpret_cast<char*>(weightsInputHidden[i].data()), HIDDEN_SIZE * sizeof(double));
        out.write(reinterpret_cast<char*>(weightsHiddenOutput.data()), HIDDEN_SIZE * sizeof(double));
        out.write(reinterpret_cast<char*>(hiddenBias.data()), HIDDEN_SIZE * sizeof(double));
        out.write(reinterpret_cast<char*>(&outputBias), sizeof(double));
        out.close();
    }

    bool loadModel(const string& filename) {
        ifstream in(filename, ios::binary);
        if (!in) return false;
        for (int i = 0; i < INPUT_SIZE; ++i)
            in.read(reinterpret_cast<char*>(weightsInputHidden[i].data()), HIDDEN_SIZE * sizeof(double));
        in.read(reinterpret_cast<char*>(weightsHiddenOutput.data()), HIDDEN_SIZE * sizeof(double));
        in.read(reinterpret_cast<char*>(hiddenBias.data()), HIDDEN_SIZE * sizeof(double));
        in.read(reinterpret_cast<char*>(&outputBias), sizeof(double));
        in.close();
        return true;
    }

    vector<double> fenToVector(const string& fen) {
        vector<double> boardVector(INPUT_SIZE, 0.0);
        int square = 0;
        for (char c : fen) {
            if (c == ' ') break;
            if (c == '/') continue;
            if (isdigit(c)) {
                square += (c - '0');
            } else {
                int pieceIdx = -1;
                switch (c) {
                    case 'P': pieceIdx = 0; break; case 'N': pieceIdx = 1; break;
                    case 'B': pieceIdx = 2; break; case 'R': pieceIdx = 3; break;
                    case 'Q': pieceIdx = 4; break; case 'K': pieceIdx = 5; break;
                    case 'p': pieceIdx = 6; break; case 'n': pieceIdx = 7; break;
                    case 'b': pieceIdx = 8; break; case 'r': pieceIdx = 9; break;
                    case 'q': pieceIdx = 10; break; case 'k': pieceIdx = 11; break;
                }
                if (pieceIdx != -1 && square < 64) {
                    boardVector[(pieceIdx * 64) + square] = 1.0;
                }
                square++;
            }
        }
        return boardVector;
    }

    double predict(const vector<double>& input, vector<double>& hiddenLayerOut) {
        hiddenLayerOut.resize(HIDDEN_SIZE);
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            double sum = hiddenBias[j];
            for (int i = 0; i < INPUT_SIZE; ++i) {
                if (input[i] > 0.0) sum += input[i] * weightsInputHidden[i][j];
            }
            hiddenLayerOut[j] = tanh(sum);
        }
        double outputSum = outputBias;
        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            outputSum += hiddenLayerOut[j] * weightsHiddenOutput[j];
        }
        return outputSum;
    }

    double trainStep(const vector<double>& input, double targetScore) {
        vector<double> hiddenOut;
        double prediction = predict(input, hiddenOut);
        double error = targetScore - prediction;

        for (int j = 0; j < HIDDEN_SIZE; ++j)
            weightsHiddenOutput[j] += LEARNING_RATE * error * hiddenOut[j];
        outputBias += LEARNING_RATE * error;

        for (int j = 0; j < HIDDEN_SIZE; ++j) {
            double hiddenError = error * weightsHiddenOutput[j] * (1.0 - hiddenOut[j] * hiddenOut[j]);
            hiddenBias[j] += LEARNING_RATE * hiddenError;
            for (int i = 0; i < INPUT_SIZE; ++i) {
                if (input[i] > 0.0)
                    weightsInputHidden[i][j] += LEARNING_RATE * hiddenError * input[i];
            }
        }
        return error * error;
    }
};

string generateSimulatedPosition(mt19937& gen, double& outEval) {
    vector<string> openings = {
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6",
        "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3"
    };
    uniform_int_distribution<> idxDist(0, openings.size() - 1);
    uniform_real_distribution<> scoreDist(-0.5, 0.5);
    outEval = scoreDist(gen);
    return openings[idxDist(gen)];
}

int main() {
    curl_global_init(CURL_GLOBAL_ALL);
    ChessAI ai;

    mt19937 gen(random_device{}());
    vector<TrainingSample> uploadBatch;

    long long totalSteps = 0;
    long long nextSaveStep = 2; // เป้าหมายการบันทึก: 2, 4, 16, 256, 65536, ...

    cout << "[System] Starting 24/7 Cloud Training Loop (Quadratic Checkpoints)..." << endl;

    while (true) {
        double evalScore = 0.0;
        string fen = generateSimulatedPosition(gen, evalScore);

        double loss = ai.trainStep(ai.fenToVector(fen), evalScore);
        totalSteps++;

        // 1. บันทึกเก็บประวัติถาวรเมื่อถึงรอบที่ยกกำลังสอง (2, 4, 16, 256, 65536...)
        if (totalSteps == nextSaveStep) {
            cout << "[Checkpoint] Saving Milestone Step #" << totalSteps << endl;
            uploadBatch.push_back({totalSteps, fen, evalScore});
            
            // คำนวณเป้าหมายถัดไปเป็นกำลังสองของตัวเดิม (ป้องกันเลขล้นเกินขีดจำกัด long long)
            if (nextSaveStep <= 3000000000LL) {
                nextSaveStep = nextSaveStep * nextSaveStep;
            }
        }

        // 2. ทุกๆ 50 ตาเดิน อัปเดตช่องถ่ายทอดสด (slot_id = 1) และเซฟสมอง AI
        if (totalSteps % 50 == 0) {
            // ใส่ slot_id = 1 เพื่อทับข้อมูลเก่าสำหรับหน้าเว็บดูสด (กินพื้นที่แค่ 1 แถวตลอดกาล)
            uploadBatch.push_back({1, fen, evalScore});

            cout << "[Progress] Steps: " << totalSteps << " | Next Milestone: " << nextSaveStep << " | Loss: " << loss << endl;
            bulkUpsertToSupabase(uploadBatch);
            uploadBatch.clear();

            ai.saveModel(MODEL_FILE);
            uploadWeightsToSupabase(MODEL_FILE);
        }
        this_thread::sleep_for(chrono::milliseconds(50));
    }

    curl_global_cleanup();
    return 0;
}
