"""
Question 3: Player Scout Report - Top Performers Analysis
Identify top 5 shot-takers using goal probability model and advanced metrics.
"""
# Implement by: Alireza Sepehri

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from io import BytesIO
import base64

def preprocess_data(df):
    """Preprocess data for model prediction."""
    features = ['playType', 'bodyPart', 'x', 'y', 'interveningOpponents',
                'interveningTeammates', 'interferenceOnShooter', 'minute', 'second']
    X = df[features].copy()

    le_playType = LabelEncoder()
    le_bodyPart = LabelEncoder()
    le_interference = LabelEncoder()

    X['playType'] = le_playType.fit_transform(X['playType'])
    X['bodyPart'] = le_bodyPart.fit_transform(X['bodyPart'])
    X['interferenceOnShooter'] = le_interference.fit_transform(X['interferenceOnShooter'])

    return X

def train_goal_model(train_df):
    """Train the goal probability model."""
    X = preprocess_data(train_df)
    y = ((train_df['outcome'] == 'گُل') | (train_df['outcome'] == 'گُل به‌خودی')).astype(int)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

def analyze_players(train_df, model):
    """Analyze players and calculate metrics."""
    X = preprocess_data(train_df)
    probabilities = model.predict_proba(X)[:, 1]
    
    train_df['xG'] = probabilities
    train_df['is_goal'] = ((train_df['outcome'] == 'گُل') | 
                           (train_df['outcome'] == 'گُل به‌خودی')).astype(int)
    
    player_stats = train_df.groupby('playerId').agg({
        'xG': ['sum', 'mean', 'count'],
        'is_goal': 'sum',
        'x': 'mean',
        'y': 'mean'
    }).reset_index()
    
    player_stats.columns = ['playerId', 'total_xG', 'avg_xG', 'total_shots',
                            'goals', 'avg_x', 'avg_y']
    
    # Calculate advanced metrics
    player_stats['conversion_rate'] = (player_stats['goals'] / 
                                       player_stats['total_shots']).fillna(0)
    player_stats['overperformance'] = (player_stats['goals'] - 
                                       player_stats['total_xG'])
    player_stats['efficiency_score'] = (player_stats['goals'] / 
                                        player_stats['total_shots'] + 
                                        player_stats['total_xG'] / 
                                        player_stats['total_shots']) / 2
    
    # Filter players with at least 5 shots for reliability
    player_stats = player_stats[player_stats['total_shots'] >= 5].copy()
    
    # Rank by combined score
    player_stats['score'] = (
        player_stats['total_xG'] * 0.4 +  # Expected goals weight
        player_stats['goals'] * 0.3 +      # Actual goals weight
        player_stats['efficiency_score'] * 0.3  # Efficiency weight
    )
    
    top_players = player_stats.nlargest(5, 'score')
    return player_stats, top_players

def create_visualizations(player_stats, top_players):
    """Create visualizations for the report."""
    fig = plt.figure(figsize=(14, 10))
    
    # 1. Top 5 players - Goals vs xG
    ax1 = plt.subplot(2, 3, 1)
    x_pos = np.arange(len(top_players))
    ax1.bar(x_pos - 0.2, top_players['goals'], 0.4, label='Actual Goals', color='#2ecc71')
    ax1.bar(x_pos + 0.2, top_players['total_xG'], 0.4, label='Expected Goals (xG)', 
            color='#3498db')
    ax1.set_ylabel('Goals')
    ax1.set_title('Top 5 Players: Goals vs xG', fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(top_players['playerId'], rotation=45)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Conversion Rate
    ax2 = plt.subplot(2, 3, 2)
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in top_players['overperformance']]
    bars = ax2.barh(top_players['playerId'], top_players['conversion_rate'] * 100, 
                     color=colors)
    ax2.set_xlabel('Conversion Rate (%)')
    ax2.set_title('Conversion Rate: Top 5 Players', fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # 3. Overperformance (Goals - xG)
    ax3 = plt.subplot(2, 3, 3)
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in top_players['overperformance']]
    ax3.barh(top_players['playerId'], top_players['overperformance'], color=colors)
    ax3.set_xlabel('Overperformance (Goals - xG)')
    ax3.set_title('Player Overperformance', fontweight='bold')
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    
    # 4. Shot Frequency
    ax4 = plt.subplot(2, 3, 4)
    ax4.bar(top_players['playerId'], top_players['total_shots'], color='#9b59b6')
    ax4.set_ylabel('Number of Shots')
    ax4.set_title('Shot Frequency: Top 5 Players', fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    # 5. Efficiency Score
    ax5 = plt.subplot(2, 3, 5)
    ax5.scatter(top_players['total_shots'], top_players['goals'], 
                s=top_players['efficiency_score']*500, alpha=0.6, color='#f39c12')
    for idx, row in top_players.iterrows():
        ax5.annotate(row['playerId'], (row['total_shots'], row['goals']),
                    fontsize=9)
    ax5.set_xlabel('Total Shots')
    ax5.set_ylabel('Goals Scored')
    ax5.set_title('Shots vs Goals (bubble = efficiency)', fontweight='bold')
    ax5.grid(alpha=0.3)
    
    # 6. xG Density Distribution
    ax6 = plt.subplot(2, 3, 6)
    ax6.hist(player_stats['avg_xG'], bins=20, color='#3498db', alpha=0.7, edgecolor='black')
    ax6.axvline(top_players['avg_xG'].mean(), color='#e74c3c', linestyle='--', 
                linewidth=2, label='Top 5 Average')
    ax6.set_xlabel('Average xG per Shot')
    ax6.set_ylabel('Player Count')
    ax6.set_title('xG Distribution vs Top 5', fontweight='bold')
    ax6.legend()
    ax6.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig

def generate_pdf_report(top_players, fig):
    """Generate professional PDF report."""
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    
    # Save figure as image
    img_buffer = BytesIO()
    fig.savefig(img_buffer, format='png', dpi=100, bbox_inches='tight')
    img_buffer.seek(0)
    img_path = 'temp_chart.png'
    with open(img_path, 'wb') as f:
        f.write(img_buffer.getvalue())
    
    # Create PDF document
    doc = SimpleDocTemplate("scout_report.pdf", pagesize=letter,
                            rightMargin=0.5*inch, leftMargin=0.5*inch,
                            topMargin=0.5*inch, bottomMargin=0.5*inch)
    
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    story.append(Paragraph("Captain Tsubasa's Team<br/>Player Scout Report", title_style))
    story.append(Spacer(1, 0.2*inch))
    
    # Subtitle
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Normal'],
        fontSize=12,
        textColor=colors.HexColor('#7f8c8d'),
        spaceAfter=20,
        alignment=TA_CENTER
    )
    story.append(Paragraph("Top 5 Shot-Takers Analysis for 2024/25 Season", subtitle_style))
    story.append(Spacer(1, 0.3*inch))
    
    # Introduction
    intro_text = """
    <b>Executive Summary</b><br/>
    This report identifies the top 5 shot-takers in the league using advanced statistical analysis. 
    We employ an Expected Goals (xG) model trained on 2024/25 season data to evaluate player quality, 
    accounting for shot location, body part, defensive pressure, and game context. Our recommendations 
    provide strategic insight for optimal team composition.
    """
    intro_style = ParagraphStyle(
        'Intro',
        parent=styles['Normal'],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=15
    )
    story.append(Paragraph(intro_text, intro_style))
    story.append(Spacer(1, 0.15*inch))
    
    # Top Players Table
    table_data = [['Rank', 'Player ID', 'Goals', 'xG', 'Shots', 'Conv. Rate', 'Over/Under']]
    for idx, (_, row) in enumerate(top_players.iterrows(), 1):
        table_data.append([
            str(idx),
            row['playerId'],
            f"{int(row['goals'])}",
            f"{row['total_xG']:.2f}",
            f"{int(row['total_shots'])}",
            f"{row['conversion_rate']*100:.1f}%",
            f"{row['overperformance']:+.2f}"
        ])
    
    table = Table(table_data, colWidths=[0.6*inch, 1*inch, 0.7*inch, 0.7*inch, 
                                         0.7*inch, 1*inch, 1*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#ecf0f1')])
    ]))
    
    story.append(Paragraph("<b>Top 5 Players: Performance Metrics</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1*inch))
    story.append(table)
    story.append(Spacer(1, 0.2*inch))
    
    # Methodology
    methodology = """
    <b>Methodology</b><br/>
    We use a Random Forest classifier trained on shot outcomes to compute Expected Goals (xG). 
    Each shot receives a probability prediction based on: location (x, y), shot type, body part, 
    defensive pressure (opposing and teammate interference), and temporal context (minute, second). 
    Player scores integrate actual goals, total xG, and efficiency metrics.
    """
    story.append(Paragraph(methodology, intro_style))
    story.append(PageBreak())
    
    # Add visualization
    story.append(Paragraph("<b>Performance Visualizations</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Image(img_path, width=7.5*inch, height=5.5*inch))
    
    # Build PDF
    doc.build(story)
    print("scout_report.pdf generated successfully!")

def main():
    """Main function."""
    print("Loading training data...")
    train_df = pd.read_csv('../q1_soccer_shots/train.csv')

    print("Training goal probability model...")
    model = train_goal_model(train_df)

    print("Analyzing players...")
    player_stats, top_players = analyze_players(train_df, model)

    print("Creating visualizations...")
    fig = create_visualizations(player_stats, top_players)

    print("Generating PDF report...")
    generate_pdf_report(top_players, fig)

    print("\nTop 5 Players:")
    print(top_players[['playerId', 'goals', 'total_xG', 'conversion_rate']].to_string())

if __name__ == "__main__":
    main()