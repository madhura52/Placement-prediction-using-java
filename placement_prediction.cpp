#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <random>
#include <algorithm>
#include <iomanip>
#include <limits>

struct Student {
    int studentID;
    double cgpa;
    int internships;
    int projects;
    int workshops;
    double aptitudeScore;
    double softSkillsRating;
    bool extracurricular;
    bool placementTraining;
    double sscMarks;
    double hscMarks;
    bool placementStatus;
};

class PlacementPredictor {
private:
    std::vector<Student> trainingData;
    std::vector<double> weights;
    double bias;
    double learningRate;
    int epochs;
    
    // Normalize features
    struct FeatureStats {
        double mean, stddev, min, max;
    };
    
    std::map<std::string, FeatureStats> featureStats;
    
public:
    PlacementPredictor(double lr = 0.01, int ep = 1000) 
        : learningRate(lr), epochs(ep), bias(0.0) {
        weights.resize(10, 0.0); // 10 features
    }
    
    // Helper function to trim whitespace from strings
    std::string trim(const std::string& str) {
        size_t first = str.find_first_not_of(' ');
        if (std::string::npos == first) {
            return str;
        }
        size_t last = str.find_last_not_of(' ');
        return str.substr(first, (last - first + 1));
    }
    
    // Helper function to convert string to boolean
    bool stringToBool(const std::string& str) {
        std::string trimmed = trim(str);
        return (trimmed == "Yes" || trimmed == "yes" || trimmed == "YES" || 
                trimmed == "True" || trimmed == "true" || trimmed == "1");
    }
    
    // Load data from CSV file
    bool loadDataFromCSV(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cout << "Error: Could not open file " << filename << std::endl;
            std::cout << "Please ensure the file exists in the current directory." << std::endl;
            return false;
        }
        
        std::string line;
        bool isFirstLine = true;
        int lineNumber = 0;
        int validRecords = 0;
        
        std::cout << "Loading data from " << filename << "..." << std::endl;
        
        while (std::getline(file, line)) {
            lineNumber++;
            
            // Skip header line
            if (isFirstLine) {
                isFirstLine = false;
                std::cout << "Header: " << line << std::endl;
                continue;
            }
            
            // Skip empty lines
            if (line.empty()) continue;
            
            std::stringstream ss(line);
            std::string cell;
            std::vector<std::string> row;
            
            // Parse CSV line (handle commas within quotes)
            bool inQuotes = false;
            std::string currentCell = "";
            
            for (char c : line) {
                if (c == '"') {
                    inQuotes = !inQuotes;
                } else if (c == ',' && !inQuotes) {
                    row.push_back(trim(currentCell));
                    currentCell = "";
                } else {
                    currentCell += c;
                }
            }
            row.push_back(trim(currentCell)); // Add the last cell
            
            // Validate row has correct number of columns
            if (row.size() < 12) {
                std::cout << "Warning: Line " << lineNumber << " has insufficient columns (" 
                          << row.size() << "), skipping..." << std::endl;
                continue;
            }
            
            try {
                Student s;
                
                // Parse each field with error handling
                s.studentID = std::stoi(row[0]);
                s.cgpa = std::stod(row[1]);
                s.internships = std::stoi(row[2]);
                s.projects = std::stoi(row[3]);
                s.workshops = std::stoi(row[4]);
                s.aptitudeScore = std::stod(row[5]);
                s.softSkillsRating = std::stod(row[6]);
                s.extracurricular = stringToBool(row[7]);
                s.placementTraining = stringToBool(row[8]);
                s.sscMarks = std::stod(row[9]);
                s.hscMarks = std::stod(row[10]);
                
                // Handle placement status (last column)
                std::string placementStr = trim(row[11]);
                s.placementStatus = (placementStr == "Placed" || placementStr == "placed" || 
                                   placementStr == "PLACED" || placementStr == "1");
                
                // Validate data ranges
                if (s.cgpa < 0 || s.cgpa > 10 || 
                    s.aptitudeScore < 0 || s.aptitudeScore > 100 ||
                    s.softSkillsRating < 0 || s.softSkillsRating > 5 ||
                    s.sscMarks < 0 || s.sscMarks > 100 ||
                    s.hscMarks < 0 || s.hscMarks > 100) {
                    std::cout << "Warning: Invalid data ranges in line " << lineNumber 
                              << ", skipping..." << std::endl;
                    continue;
                }
                
                trainingData.push_back(s);
                validRecords++;
                
            } catch (const std::exception& e) {
                std::cout << "Warning: Error parsing line " << lineNumber 
                          << " - " << e.what() << ", skipping..." << std::endl;
                continue;
            }
        }
        
        file.close();
        
        std::cout << "Data loading complete!" << std::endl;
        std::cout << "Total lines processed: " << lineNumber - 1 << std::endl;
        std::cout << "Valid records loaded: " << validRecords << std::endl;
        
        if (validRecords == 0) {
            std::cout << "Error: No valid records found in the CSV file!" << std::endl;
            return false;
        }
        
        return true;
    }
    
    // Calculate feature statistics for normalization
    void calculateFeatureStats() {
        std::vector<std::vector<double>> features(10);
        
        for (const auto& student : trainingData) {
            features[0].push_back(student.cgpa);
            features[1].push_back(student.internships);
            features[2].push_back(student.projects);
            features[3].push_back(student.workshops);
            features[4].push_back(student.aptitudeScore);
            features[5].push_back(student.softSkillsRating);
            features[6].push_back(student.extracurricular ? 1.0 : 0.0);
            features[7].push_back(student.placementTraining ? 1.0 : 0.0);
            features[8].push_back(student.sscMarks);
            features[9].push_back(student.hscMarks);
        }
        
        std::vector<std::string> featureNames = {
            "cgpa", "internships", "projects", "workshops", "aptitudeScore",
            "softSkillsRating", "extracurricular", "placementTraining", "sscMarks", "hscMarks"
        };
        
        for (int i = 0; i < 10; i++) {
            FeatureStats stats;
            double sum = 0.0;
            for (double val : features[i]) sum += val;
            stats.mean = sum / features[i].size();
            
            double variance = 0.0;
            for (double val : features[i]) {
                variance += (val - stats.mean) * (val - stats.mean);
            }
            stats.stddev = sqrt(variance / features[i].size());
            
            stats.min = *std::min_element(features[i].begin(), features[i].end());
            stats.max = *std::max_element(features[i].begin(), features[i].end());
            
            featureStats[featureNames[i]] = stats;
        }
    }
    
    // Normalize a feature value
    double normalizeFeature(const std::string& featureName, double value) {
        const auto& stats = featureStats[featureName];
        if (stats.stddev == 0) return 0.0;
        return (value - stats.mean) / stats.stddev;
    }
    
    // Extract normalized features from student
    std::vector<double> extractFeatures(const Student& student) {
        std::vector<double> features;
        features.push_back(normalizeFeature("cgpa", student.cgpa));
        features.push_back(normalizeFeature("internships", student.internships));
        features.push_back(normalizeFeature("projects", student.projects));
        features.push_back(normalizeFeature("workshops", student.workshops));
        features.push_back(normalizeFeature("aptitudeScore", student.aptitudeScore));
        features.push_back(normalizeFeature("softSkillsRating", student.softSkillsRating));
        features.push_back(normalizeFeature("extracurricular", student.extracurricular ? 1.0 : 0.0));
        features.push_back(normalizeFeature("placementTraining", student.placementTraining ? 1.0 : 0.0));
        features.push_back(normalizeFeature("sscMarks", student.sscMarks));
        features.push_back(normalizeFeature("hscMarks", student.hscMarks));
        return features;
    }
    
    // Sigmoid activation function
    double sigmoid(double z) {
        return 1.0 / (1.0 + exp(-z));
    }
    
    // Predict placement probability
    double predict(const std::vector<double>& features) {
        double z = bias;
        for (int i = 0; i < features.size(); i++) {
            z += weights[i] * features[i];
        }
        return sigmoid(z);
    }
    
    // Train the logistic regression model
    void trainModel() {
        calculateFeatureStats();
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-0.1, 0.1);
        
        // Initialize weights randomly
        for (int i = 0; i < weights.size(); i++) {
            weights[i] = dis(gen);
        }
        bias = dis(gen);
        
        // Training loop
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0.0;
            
            for (const auto& student : trainingData) {
                std::vector<double> features = extractFeatures(student);
                double prediction = predict(features);
                double target = student.placementStatus ? 1.0 : 0.0;
                
                // Calculate loss
                double loss = -(target * log(prediction + 1e-15) + (1 - target) * log(1 - prediction + 1e-15));
                totalLoss += loss;
                
                // Calculate gradients
                double error = prediction - target;
                
                // Update weights
                for (int i = 0; i < weights.size(); i++) {
                    weights[i] -= learningRate * error * features[i];
                }
                bias -= learningRate * error;
            }
            
            if (epoch % 100 == 0) {
                std::cout << "Epoch " << epoch << ", Loss: " << totalLoss / trainingData.size() << std::endl;
            }
        }
    }
    
    // Evaluate model accuracy
    double evaluateAccuracy() {
        int correct = 0;
        int total = trainingData.size();
        
        for (const auto& student : trainingData) {
            std::vector<double> features = extractFeatures(student);
            double probability = predict(features);
            bool predicted = probability > 0.5;
            
            if (predicted == student.placementStatus) {
                correct++;
            }
        }
        
        return (double)correct / total;
    }
    
    // Display first 10 records
    void displayFirst10Records() {
        std::cout << "\n=== FIRST 10 RECORDS OF DATASET ===\n";
        std::cout << std::setw(5) << "ID" << std::setw(8) << "CGPA" << std::setw(8) << "Intern" 
                  << std::setw(8) << "Proj" << std::setw(8) << "Work" << std::setw(8) << "Apt" 
                  << std::setw(8) << "Soft" << std::setw(8) << "Extra" << std::setw(8) << "Train" 
                  << std::setw(8) << "SSC" << std::setw(8) << "HSC" << std::setw(12) << "Status" << std::endl;
        std::cout << std::string(100, '-') << std::endl;
        
        for (int i = 0; i < std::min(10, (int)trainingData.size()); i++) {
            const auto& s = trainingData[i];
            std::cout << std::setw(5) << s.studentID 
                      << std::setw(8) << std::fixed << std::setprecision(1) << s.cgpa
                      << std::setw(8) << s.internships
                      << std::setw(8) << s.projects
                      << std::setw(8) << s.workshops
                      << std::setw(8) << std::fixed << std::setprecision(0) << s.aptitudeScore
                      << std::setw(8) << std::fixed << std::setprecision(1) << s.softSkillsRating
                      << std::setw(8) << (s.extracurricular ? "Yes" : "No")
                      << std::setw(8) << (s.placementTraining ? "Yes" : "No")
                      << std::setw(8) << std::fixed << std::setprecision(0) << s.sscMarks
                      << std::setw(8) << std::fixed << std::setprecision(0) << s.hscMarks
                      << std::setw(12) << (s.placementStatus ? "Placed" : "NotPlaced") << std::endl;
        }
    }
    
    // Save predictions to CSV
    void savePredictionsToCSV(const std::string& filename) {
        std::ofstream file(filename);
        file << "StudentID,CGPA,Internships,Projects,Workshops,AptitudeScore,SoftSkillsRating,"
             << "ExtracurricularActivities,PlacementTraining,SSC_Marks,HSC_Marks,"
             << "ActualStatus,PredictedStatus,PredictionProbability\n";
        
        for (const auto& student : trainingData) {
            std::vector<double> features = extractFeatures(student);
            double probability = predict(features);
            bool predicted = probability > 0.5;
            
            file << student.studentID << ","
                 << student.cgpa << ","
                 << student.internships << ","
                 << student.projects << ","
                 << student.workshops << ","
                 << student.aptitudeScore << ","
                 << student.softSkillsRating << ","
                 << (student.extracurricular ? "Yes" : "No") << ","
                 << (student.placementTraining ? "Yes" : "No") << ","
                 << student.sscMarks << ","
                 << student.hscMarks << ","
                 << (student.placementStatus ? "Placed" : "NotPlaced") << ","
                 << (predicted ? "Placed" : "NotPlaced") << ","
                 << probability << "\n";
        }
        
        file.close();
        std::cout << "Predictions saved to " << filename << std::endl;
    }
    
    // Generate summary statistics
    void generateSummary() {
        int totalStudents = trainingData.size();
        int placedStudents = 0;
        double avgCGPA = 0.0;
        
        for (const auto& student : trainingData) {
            if (student.placementStatus) placedStudents++;
            avgCGPA += student.cgpa;
        }
        
        avgCGPA /= totalStudents;
        double placementRate = (double)placedStudents / totalStudents * 100;
        
        std::cout << "\n=== DATASET SUMMARY ===\n";
        std::cout << "Total Students: " << totalStudents << std::endl;
        std::cout << "Placed Students: " << placedStudents << std::endl;
        std::cout << "Not Placed Students: " << (totalStudents - placedStudents) << std::endl;
        std::cout << "Placement Rate: " << std::fixed << std::setprecision(2) << placementRate << "%" << std::endl;
        std::cout << "Average CGPA: " << std::fixed << std::setprecision(2) << avgCGPA << std::endl;
    }
    
    // Helper function for safe input
    template<typename T>
    T getValidInput(const std::string& prompt, T minVal, T maxVal) {
        T value;
        while (true) {
            std::cout << prompt;
            if (std::cin >> value) {
                if (value >= minVal && value <= maxVal) {
                    return value;
                } else {
                    std::cout << " Invalid input! Please enter a value between " 
                              << minVal << " and " << maxVal << ".\n";
                }
            } else {
                std::cout << " Invalid input! Please enter a valid number.\n";
                std::cin.clear();
                std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            }
        }
    }
    
    // Helper function for yes/no input
    bool getYesNoInput(const std::string& prompt) {
        std::string input;
        while (true) {
            std::cout << prompt << " (y/n): ";
            std::cin >> input;
            if (input == "y" || input == "Y" || input == "yes" || input == "Yes" || input == "YES") {
                return true;
            } else if (input == "n" || input == "N" || input == "no" || input == "No" || input == "NO") {
                return false;
            } else {
                std::cout << " Please enter 'y' for yes or 'n' for no.\n";
            }
        }
    }
    
    // Interactive prediction for new student
    void predictNewStudent() {
        std::cout << "\n=== PLACEMENT PREDICTION FOR NEW STUDENT ===\n";
        std::cout << "Please enter the following information:\n\n";
        
        Student newStudent;
        
        // Get input with validation
        newStudent.studentID = getValidInput<int>(" Student ID (1-99999): ", 1, 99999);
        newStudent.cgpa = getValidInput<double>(" CGPA (0.0-10.0): ", 0.0, 10.0);
        newStudent.internships = getValidInput<int>(" Number of Internships (0-10): ", 0, 10);
        newStudent.projects = getValidInput<int>(" Number of Projects (0-20): ", 0, 20);
        newStudent.workshops = getValidInput<int>(" Number of Workshops/Certifications (0-20): ", 0, 20);
        newStudent.aptitudeScore = getValidInput<double>(" Aptitude Test Score (0-100): ", 0.0, 100.0);
        newStudent.softSkillsRating = getValidInput<double>(" Soft Skills Rating (0.0-5.0): ", 0.0, 5.0);
        newStudent.extracurricular = getYesNoInput(" Participated in Extracurricular Activities?");
        newStudent.placementTraining = getYesNoInput(" Attended Placement Training?");
        newStudent.sscMarks = getValidInput<double>(" SSC Marks (0-100): ", 0.0, 100.0);
        newStudent.hscMarks = getValidInput<double>(" HSC Marks (0-100): ", 0.0, 100.0);
        
        // Make prediction
        std::vector<double> features = extractFeatures(newStudent);
        double probability = predict(features);
        bool predicted = probability > 0.5;
        
        // Display results
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << " PLACEMENT PREDICTION RESULTS" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        
        std::cout << "\n Student Information Summary:" << std::endl;
        std::cout << "   Student ID: " << newStudent.studentID << std::endl;
        std::cout << "   CGPA: " << std::fixed << std::setprecision(2) << newStudent.cgpa << std::endl;
        std::cout << "   Internships: " << newStudent.internships << std::endl;
        std::cout << "   Projects: " << newStudent.projects << std::endl;
        std::cout << "   Workshops: " << newStudent.workshops << std::endl;
        std::cout << "   Aptitude Score: " << std::fixed << std::setprecision(1) << newStudent.aptitudeScore << std::endl;
        std::cout << "   Soft Skills: " << std::fixed << std::setprecision(1) << newStudent.softSkillsRating << "/5.0" << std::endl;
        std::cout << "   Extracurricular: " << (newStudent.extracurricular ? "Yes" : "No") << std::endl;
        std::cout << "   Placement Training: " << (newStudent.placementTraining ? "Yes" : "No") << std::endl;
        std::cout << "   SSC Marks: " << std::fixed << std::setprecision(1) << newStudent.sscMarks << "%" << std::endl;
        std::cout << "   HSC Marks: " << std::fixed << std::setprecision(1) << newStudent.hscMarks << "%" << std::endl;
        
        std::cout << "\nPREDICTION RESULTS:" << std::endl;
        std::cout << " Placement Probability: " << std::fixed << std::setprecision(2) << probability * 100 << "%" << std::endl;
        
        if (predicted) {
            std::cout << "PREDICTION: LIKELY TO BE PLACED" << std::endl;
            if (probability > 0.8) {
                std::cout << "Confidence Level: HIGH" << std::endl;
            } else if (probability > 0.6) {
                std::cout << "Confidence Level: MEDIUM" << std::endl;
            } else {
                std::cout << "Confidence Level: LOW" << std::endl;
            }
        } else {
            std::cout << "PREDICTION: UNLIKELY TO BE PLACED" << std::endl;
            std::cout << "Recommendations for improvement:" << std::endl;
            
            // Provide recommendations based on current scores
            if (newStudent.cgpa < 7.0) {
                std::cout << "Focus on improving academic performance (CGPA)" << std::endl;
            }
            if (newStudent.internships < 2) {
                std::cout << "Gain more internship experience" << std::endl;
            }
            if (newStudent.projects < 3) {
                std::cout << "Work on more projects to build portfolio" << std::endl;
            }
            if (newStudent.aptitudeScore < 70) {
                std::cout << "Improve aptitude test performance" << std::endl;
            }
            if (newStudent.softSkillsRating < 4.0) {
                std::cout << "Develop better soft skills" << std::endl;
            }
            if (!newStudent.extracurricular) {
                std::cout << "Participate in extracurricular activities" << std::endl;
            }
            if (!newStudent.placementTraining) {
                std::cout << "Attend placement training sessions" << std::endl;
            }
        }
        
        std::cout << "\n" << std::string(60, '=') << std::endl;
        
        // Save individual prediction
        std::ofstream file("individual_prediction.csv", std::ios::app);
        if (file.tellp() == 0) {
            file << "StudentID,CGPA,Internships,Projects,Workshops,AptitudeScore,SoftSkillsRating,"
                 << "ExtracurricularActivities,PlacementTraining,SSC_Marks,HSC_Marks,"
                 << "PredictedStatus,PredictionProbability\n";
        }
        
        file << newStudent.studentID << ","
             << newStudent.cgpa << ","
             << newStudent.internships << ","
             << newStudent.projects << ","
             << newStudent.workshops << ","
             << newStudent.aptitudeScore << ","
             << newStudent.softSkillsRating << ","
             << (newStudent.extracurricular ? "Yes" : "No") << ","
             << (newStudent.placementTraining ? "Yes" : "No") << ","
             << newStudent.sscMarks << ","
             << newStudent.hscMarks << ","
             << (predicted ? "Placed" : "NotPlaced") << ","
             << probability << "\n";
        file.close();
        
        std::cout << " Individual prediction saved to 'individual_prediction.csv'" << std::endl;
    }
    
    // Display interactive menu
    void showMenu() {
        int choice;
        do {
            std::cout << "\n" << std::string(50, '=') << std::endl;
            std::cout << " PLACEMENT PREDICTION SYSTEM MENU" << std::endl;
            std::cout << std::string(50, '=') << std::endl;
            std::cout << "1. View Dataset Analysis (Original Output)" << std::endl;
            std::cout << "2. Predict Placement for New Student" << std::endl;
            std::cout << "3. Generate Python Visualizations" << std::endl;
            std::cout << "4. Exit" << std::endl;
            std::cout << std::string(50, '=') << std::endl;
            std::cout << "Enter your choice (1-4): ";
            
            if (!(std::cin >> choice)) {
                std::cin.clear();
                std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                std::cout << "Invalid input! Please enter a number between 1-4.\n";
                continue;
            }
            
            switch (choice) {
                case 1:
                    displayFirst10Records();
                    generateSummary();
                    std::cout << "\n=== MODEL PERFORMANCE ===\n";
                    std::cout << "Classification Accuracy: " << std::fixed << std::setprecision(4) 
                              << evaluateAccuracy() * 100 << "%" << std::endl;
                    break;
                    
                case 2:
                    predictNewStudent();
                    break;
                    
                case 3:
                    std::cout << "\n To run Python visualizations:" << std::endl;
                    std::cout << "1. Make sure you have the 'placement_predictions.csv' file" << std::endl;
                    std::cout << "2. Run: python placement_visualization.py" << std::endl;
                    std::cout << "3. Choose visualization options from the interactive menu" << std::endl;
                    break;
                    
                case 4:
                    std::cout << "\n Thank you for using the Placement Prediction System!" << std::endl;
                    break;
                    
                default:
                    std::cout << " Invalid choice! Please select 1-4." << std::endl;
            }
            
        } while (choice != 4);
    }
};

int main() {
    std::cout << " === PLACEMENT PREDICTION SYSTEM ===\n\n";
    
    PlacementPredictor predictor(0.01, 1000);
    
    std::cout << "Loading dataset from CSV file...\n";
    std::string csvFilename = "EDA7placedata v2.0 synthetic.csv";
    
    if (!predictor.loadDataFromCSV(csvFilename)) {
        std::cout << "\n Failed to load data from " << csvFilename << std::endl;
        std::cout << "Please ensure:" << std::endl;
        std::cout << "1. The file '" << csvFilename << "' exists in the current directory" << std::endl;
        std::cout << "2. The file has the correct format with proper headers" << std::endl;
        std::cout << "3. The file is not corrupted or locked by another program" << std::endl;
        
        std::cout << "\nExpected CSV format:" << std::endl;
        std::cout << "StudentID,CGPA,Internships,Projects,Workshops/Certifications,AptitudeTestScore," << std::endl;
        std::cout << "SoftSkillsRating,ExtracurricularActivities,PlacementTraining,SSC_Marks,HSC_Marks,PlacementStatus" << std::endl;
        
        return 1;
    }
    
    std::cout << "\n Dataset loaded successfully!" << std::endl;
    std::cout << "Training machine learning model...\n";
    predictor.trainModel();
    
    std::cout << "\n Model trained successfully!" << std::endl;
    
    // Generate predictions file for Python visualization
    predictor.savePredictionsToCSV("placement_predictions.csv");
    
    // Show interactive menu
    predictor.showMenu();
    
    return 0;
}