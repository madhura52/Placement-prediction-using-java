import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

class PlacementVisualizer:
    def __init__(self, filename='placement_predictions.csv'):
        """Initialize the visualizer with data from CSV file"""
        try:
            self.df = pd.read_csv(filename)
            print(f"✅ Successfully loaded {len(self.df)} records from {filename}")
            
            # Set up the plotting style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # Configure matplotlib for better display
            plt.rcParams['figure.facecolor'] = 'white'
            plt.rcParams['axes.facecolor'] = 'white'
            plt.rcParams['savefig.facecolor'] = 'white'
            plt.rcParams['savefig.bbox'] = 'tight'
            
        except FileNotFoundError:
            print(f"❌ Error: Could not find {filename}")
            print("Please ensure the C++ program has been run first to generate the predictions file.")
            raise
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            raise
    
    def display_basic_stats(self):
        """Display basic statistics about the dataset"""
        print("\n" + "="*60)
        print("📊 DATASET OVERVIEW")
        print("="*60)
        
        total_students = len(self.df)
        actual_placed = len(self.df[self.df['ActualStatus'] == 'Placed'])
        predicted_placed = len(self.df[self.df['PredictedStatus'] == 'Placed'])
        
        print(f"📈 Total Students: {total_students}")
        print(f"👥 Actually Placed: {actual_placed} ({actual_placed/total_students*100:.1f}%)")
        print(f"🎯 Predicted Placed: {predicted_placed} ({predicted_placed/total_students*100:.1f}%)")
        
        # Model accuracy
        correct_predictions = len(self.df[self.df['ActualStatus'] == self.df['PredictedStatus']])
        accuracy = correct_predictions / total_students * 100
        print(f"🎯 Model Accuracy: {accuracy:.2f}%")
        
        print(f"\n📊 Feature Statistics:")
        print(f"   Average CGPA: {self.df['CGPA'].mean():.2f}")
        print(f"   Average Internships: {self.df['Internships'].mean():.1f}")
        print(f"   Average Projects: {self.df['Projects'].mean():.1f}")
        print(f"   Average Aptitude Score: {self.df['AptitudeScore'].mean():.1f}")
        print("="*60)
    
    def plot_placement_distribution(self):
        """Plot placement status distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Actual vs Predicted Placement Distribution
        actual_counts = self.df['ActualStatus'].value_counts()
        predicted_counts = self.df['PredictedStatus'].value_counts()
        
        # Plot 1: Actual Placement Distribution
        colors1 = ['#ff6b6b', '#4ecdc4']
        wedges1, texts1, autotexts1 = axes[0].pie(actual_counts.values, 
                                                  labels=actual_counts.index,
                                                  autopct='%1.1f%%',
                                                  colors=colors1,
                                                  startangle=90,
                                                  explode=(0.05, 0.05))
        axes[0].set_title('📊 Actual Placement Distribution', fontsize=14, fontweight='bold', pad=20)
        
        # Plot 2: Predicted Placement Distribution
        colors2 = ['#ff9999', '#66b3ff']
        wedges2, texts2, autotexts2 = axes[1].pie(predicted_counts.values,
                                                  labels=predicted_counts.index,
                                                  autopct='%1.1f%%',
                                                  colors=colors2,
                                                  startangle=90,
                                                  explode=(0.05, 0.05))
        axes[1].set_title('🎯 Predicted Placement Distribution', fontsize=14, fontweight='bold', pad=20)
        
        # Style improvements
        for autotext in autotexts1 + autotexts2:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(12)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_analysis(self):
        """Plot comprehensive feature analysis"""
        fig, axes = plt.subplots(2, 3, figsize=(10,8))
        fig.suptitle('📈 Feature Analysis by Placement Status', fontsize=16, fontweight='bold', y=0.98)
        
        # Define features to analyze
        features = ['CGPA', 'Internships', 'Projects', 'AptitudeScore', 'SoftSkillsRating', 'PredictionProbability']
        titles = ['🎓 CGPA Distribution', '💼 Internships Count', '🔬 Projects Count', 
                 '🧠 Aptitude Scores', '💬 Soft Skills Rating', '🎯 Prediction Probability']
        
        for i, (feature, title) in enumerate(zip(features, titles)):
            row, col = i // 3, i % 3
            ax = axes[row, col]
            
            # Create boxplot
            placed_data = self.df[self.df['ActualStatus'] == 'Placed'][feature]
            not_placed_data = self.df[self.df['ActualStatus'] == 'NotPlaced'][feature]
            
            box_data = [not_placed_data, placed_data]
            box_labels = ['Not Placed', 'Placed']
            
            bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
            
            # Color the boxes
            colors = ['#ff6b6b', '#4ecdc4']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
            ax.grid(True, alpha=0.3)
            
            # Add mean values as text
            mean_not_placed = not_placed_data.mean()
            mean_placed = placed_data.mean()
            ax.text(0.02, 0.98, f'Avg: {mean_not_placed:.2f}', transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='#ff6b6b', alpha=0.7))
            ax.text(0.98, 0.98, f'Avg: {mean_placed:.2f}', transform=ax.transAxes, 
                   verticalalignment='top', horizontalalignment='right', 
                   bbox=dict(boxstyle='round', facecolor='#4ecdc4', alpha=0.7))
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap of numerical features"""
        plt.figure(figsize=(8,5 ))
        
        # Select numerical columns
        numerical_cols = ['CGPA', 'Internships', 'Projects', 'Workshops', 'AptitudeScore', 
                         'SoftSkillsRating', 'SSC_Marks', 'HSC_Marks', 'PredictionProbability']
        
        # Calculate correlation matrix
        corr_matrix = self.df[numerical_cols].corr()
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdYlBu_r', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, fmt='.2f')
        
        plt.title('🔗 Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self):
        """Plot confusion matrix for model performance"""
        # Create confusion matrix
        y_true = [1 if status == 'Placed' else 0 for status in self.df['ActualStatus']]
        y_pred = [1 if status == 'Placed' else 0 for status in self.df['PredictedStatus']]
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(5,3))
        
        # Plot confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Placed', 'Placed'],
                   yticklabels=['Not Placed', 'Placed'],
                   square=True, linewidths=2)
        
        plt.title('📊 Model Performance - Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Status', fontsize=12, fontweight='bold')
        plt.ylabel('Actual Status', fontsize=12, fontweight='bold')
        
        # Add accuracy text
        accuracy = (cm[0,0] + cm[1,1]) / cm.sum()
        plt.text(-0.12, -0.18, f'Accuracy: {accuracy:.2%}', 
                horizontalalignment='center', transform=plt.gca().transAxes,
                fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        # Print classification report
        print("\n📋 DETAILED CLASSIFICATION REPORT:")
        print("="*50)
        target_names = ['Not Placed', 'Placed']
        print(classification_report(y_true, y_pred, target_names=target_names))
    
    def plot_probability_distribution(self):
        """Plot prediction probability distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(10, 6))
        
        # Plot 1: Histogram of prediction probabilities
        placed_probs = self.df[self.df['ActualStatus'] == 'Placed']['PredictionProbability']
        not_placed_probs = self.df[self.df['ActualStatus'] == 'NotPlaced']['PredictionProbability']
        
        axes[0].hist(not_placed_probs, bins=20, alpha=0.7, label='Actually Not Placed', 
                    color='#ff6b6b', edgecolor='black')
        axes[0].hist(placed_probs, bins=20, alpha=0.7, label='Actually Placed', 
                    color='#4ecdc4', edgecolor='black')
        axes[0].set_xlabel('Prediction Probability', fontweight='bold')
        axes[0].set_ylabel('Frequency', fontweight='bold')
        axes[0].set_title('🎯 Prediction Probability Distribution', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
        
        # Plot 2: Probability vs Actual Status (Violin plot)
        data_for_violin = []
        labels_for_violin = []
        
        for status in ['NotPlaced', 'Placed']:
            probs = self.df[self.df['ActualStatus'] == status]['PredictionProbability']
            data_for_violin.append(probs)
            labels_for_violin.append(status.replace('NotPlaced', 'Not Placed'))
        
        violin_parts = axes[1].violinplot(data_for_violin, positions=[1, 2], showmeans=True, widths=0.8)
        
        # Color the violin plots
        colors = ['#ff6b6b', '#4ecdc4']
        for pc, color in zip(violin_parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        axes[1].set_xticks([1, 2])
        axes[1].set_xticklabels(labels_for_violin)
        axes[1].set_ylabel('Prediction Probability', fontweight='bold')
        axes[1].set_title('🎻 Probability Distribution by Actual Status', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0.5, color='red', linestyle='--', linewidth=2, alpha=0.8)
        
        plt.tight_layout()
        plt.show()
    
    def plot_academic_performance(self):
        """Plot academic performance analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        fig.suptitle('🎓 Academic Performance Analysis', fontsize=16, fontweight='bold', y=0.98)
        
        # Plot 1: CGPA vs Placement
        placed = self.df[self.df['ActualStatus'] == 'Placed']
        not_placed = self.df[self.df['ActualStatus'] == 'NotPlaced']
        
        axes[0,0].scatter(not_placed['CGPA'], not_placed['AptitudeScore'], 
                         alpha=0.6, c='#ff6b6b', label='Not Placed', s=50)
        axes[0,0].scatter(placed['CGPA'], placed['AptitudeScore'], 
                         alpha=0.6, c='#4ecdc4', label='Placed', s=50)
        axes[0,0].set_xlabel('CGPA', fontweight='bold')
        axes[0,0].set_ylabel('Aptitude Score', fontweight='bold')
        axes[0,0].set_title('🎯 CGPA vs Aptitude Score', fontweight='bold')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Plot 2: SSC vs HSC performance
        axes[0,1].scatter(not_placed['SSC_Marks'], not_placed['HSC_Marks'], 
                         alpha=0.6, c='#ff6b6b', label='Not Placed', s=50)
        axes[0,1].scatter(placed['SSC_Marks'], placed['HSC_Marks'], 
                         alpha=0.6, c='#4ecdc4', label='Placed', s=50)
        axes[0,1].set_xlabel('SSC Marks', fontweight='bold')
        axes[0,1].set_ylabel('HSC Marks', fontweight='bold')
        axes[0,1].set_title('📚 SSC vs HSC Performance', fontweight='bold')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # Plot 3: CGPA distribution
        axes[1,0].hist(not_placed['CGPA'], bins=15, alpha=0.7, label='Not Placed', 
                      color='#ff6b6b', edgecolor='black')
        axes[1,0].hist(placed['CGPA'], bins=15, alpha=0.7, label='Placed', 
                      color='#4ecdc4', edgecolor='black')
        axes[1,0].set_xlabel('CGPA', fontweight='bold')
        axes[1,0].set_ylabel('Frequency', fontweight='bold')
        axes[1,0].set_title('📊 CGPA Distribution', fontweight='bold')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # Plot 4: Soft Skills vs Placement
        soft_skills_counts = self.df.groupby(['SoftSkillsRating', 'ActualStatus']).size().unstack(fill_value=0)
        soft_skills_counts.plot(kind='bar', ax=axes[1,1], color=['#ff6b6b', '#4ecdc4'], width=0.8)
        axes[1,1].set_xlabel('Soft Skills Rating', fontweight='bold')
        axes[1,1].set_ylabel('Number of Students', fontweight='bold')
        axes[1,1].set_title('💬 Soft Skills vs Placement', fontweight='bold')
        axes[1,1].legend(title='Status')
        axes[1,1].tick_params(axis='x', rotation=0)
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_experience_analysis(self):
        """Plot experience and activities analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        fig.suptitle('💼 Experience & Activities Analysis', fontsize=16, fontweight='bold', y=0.98)
        
        # Plot 1: Internships vs Projects
        placed = self.df[self.df['ActualStatus'] == 'Placed']
        not_placed = self.df[self.df['ActualStatus'] == 'NotPlaced']
        
        axes[0,0].scatter(not_placed['Internships'], not_placed['Projects'], 
                         alpha=0.6, c='#ff6b6b', label='Not Placed', s=60)
        axes[0,0].scatter(placed['Internships'], placed['Projects'], 
                         alpha=0.6, c='#4ecdc4', label='Placed', s=60)
        axes[0,0].set_xlabel('Number of Internships', fontweight='bold')
        axes[0,0].set_ylabel('Number of Projects', fontweight='bold')
        axes[0,0].set_title('💼 Internships vs Projects', fontweight='bold')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Plot 2: Workshops distribution
        workshop_data = [not_placed['Workshops'], placed['Workshops']]
        bp = axes[0,1].boxplot(workshop_data, labels=['Not Placed', 'Placed'], patch_artist=True)
        colors = ['#ff6b6b', '#4ecdc4']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axes[0,1].set_ylabel('Number of Workshops', fontweight='bold')
        axes[0,1].set_title('🎪 Workshops/Certifications', fontweight='bold')
        axes[0,1].grid(True, alpha=0.3)
        
        # Plot 3: Extracurricular Activities
        extra_counts = self.df.groupby(['ExtracurricularActivities', 'ActualStatus']).size().unstack(fill_value=0)
        extra_counts.plot(kind='bar', ax=axes[1,0], color=['#ff6b6b', '#4ecdc4'], width=0.6)
        axes[1,0].set_xlabel('Extracurricular Activities', fontweight='bold')
        axes[1,0].set_ylabel('Number of Students', fontweight='bold')
        axes[1,0].set_title('🏆 Extracurricular Activities Impact', fontweight='bold')
        axes[1,0].legend(title='Placement Status')
        axes[1,0].tick_params(axis='x', rotation=0)
        axes[1,0].grid(True, alpha=0.3)
        
        # Plot 4: Placement Training
        training_counts = self.df.groupby(['PlacementTraining', 'ActualStatus']).size().unstack(fill_value=0)
        training_counts.plot(kind='bar', ax=axes[1,1], color=['#ff6b6b', '#4ecdc4'], width=0.6)
        axes[1,1].set_xlabel('Placement Training', fontweight='bold')
        axes[1,1].set_ylabel('Number of Students', fontweight='bold')
        axes[1,1].set_title('🎯 Placement Training Impact', fontweight='bold')
        axes[1,1].legend(title='Placement Status')
        axes[1,1].tick_params(axis='x', rotation=0)
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def show_interactive_menu(self):
        """Display interactive menu for visualization options"""
        while True:
            print("\n" + "="*60)
            print("📊 PLACEMENT PREDICTION VISUALIZATION MENU")
            print("="*60)
            print("1. 📈 Basic Statistics & Overview")
            print("2. 🥧 Placement Distribution (Pie Charts)")
            print("3. 📊 Feature Analysis (Box Plots)")
            print("4. 🔗 Feature Correlation Heatmap")
            print("5. 🎯 Model Performance (Confusion Matrix)")
            print("6. 📊 Prediction Probability Analysis")
            print("7. 🎓 Academic Performance Analysis")
            print("8. 💼 Experience & Activities Analysis")
            print("9. 🌟 Show All Visualizations")
            print("10. ❌ Exit")
            print("="*60)
            
            try:
                choice = input("Enter your choice (1-10): ").strip()
                
                if choice == '1':
                    self.display_basic_stats()
                    
                elif choice == '2':
                    print("\n🥧 Generating placement distribution charts...")
                    self.plot_placement_distribution()
                    
                elif choice == '3':
                    print("\n📊 Generating feature analysis...")
                    self.plot_feature_analysis()
                    
                elif choice == '4':
                    print("\n🔗 Generating correlation heatmap...")
                    self.plot_correlation_heatmap()
                    
                elif choice == '5':
                    print("\n🎯 Generating model performance analysis...")
                    self.plot_confusion_matrix()
                    
                elif choice == '6':
                    print("\n📊 Generating probability analysis...")
                    self.plot_probability_distribution()
                    
                elif choice == '7':
                    print("\n🎓 Generating academic performance analysis...")
                    self.plot_academic_performance()
                    
                elif choice == '8':
                    print("\n💼 Generating experience & activities analysis...")
                    self.plot_experience_analysis()
                    
                elif choice == '9':
                    print("\n🌟 Generating all visualizations...")
                    self.display_basic_stats()
                    print("\n📊 Creating visualizations... Please wait...")
                    
                    # Generate all plots with proper spacing
                    self.plot_placement_distribution()
                    input("Press Enter to continue to next visualization...")
                    
                    self.plot_feature_analysis()
                    input("Press Enter to continue to next visualization...")
                    
                    self.plot_correlation_heatmap()
                    input("Press Enter to continue to next visualization...")
                    
                    self.plot_confusion_matrix()
                    input("Press Enter to continue to next visualization...")
                    
                    self.plot_probability_distribution()
                    input("Press Enter to continue to next visualization...")
                    
                    self.plot_academic_performance()
                    input("Press Enter to continue to next visualization...")
                    
                    self.plot_experience_analysis()
                    
                    print("\n✅ All visualizations completed!")
                    
                elif choice == '10':
                    print("\n👋 Thank you for using the Placement Prediction Visualizer!")
                    break
                    
                else:
                    print("❌ Invalid choice! Please select a number between 1-10.")
                    
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")
                print("Please try again.")

def main():
    """Main function to run the visualization system"""
    print("🚀 PLACEMENT PREDICTION VISUALIZATION SYSTEM")
    print("=" * 50)
    
    try:
        # Initialize visualizer
        visualizer = PlacementVisualizer()
        
        # Show interactive menu
        visualizer.show_interactive_menu()
        
    except FileNotFoundError:
        print("\n💡 To generate the required data file:")
        print("1. Compile and run the C++ program first")
        print("2. Choose option 1 from the C++ menu to generate predictions")
        print("3. Then run this Python script")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please check your data file and try again.")

if __name__ == "__main__":
    main()