pipeline {
    agent any

    environment {
        DOCKER_IMAGE = 'i222042/engine-predictive-maintenance-app'
        HF_TOKEN = credentials('hf-token') // Make sure to add this secret in Jenkins
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install Dependencies') {
            steps {
                sh 'pip install -r requirements.txt'
            }
        }

        stage('Static Analysis') {
            steps {
                sh 'flake8 src/ --count --select=E9,F63,F7,F82 --show-source --statistics'
            }
        }

        stage('Docker Build') {
            steps {
                sh "docker build -t ${DOCKER_IMAGE}:latest ."
            }
        }

        stage('Docker Test') {
            steps {
                sh "docker run --rm ${DOCKER_IMAGE}:latest python -c 'import src.config; print(\"Container sanity check passed\")'"
            }
        }
    }

    post {
        success {
            echo 'Pipeline completed successfully!'
        }
        failure {
            echo 'Pipeline failed. Please check the logs.'
        }
    }
}
