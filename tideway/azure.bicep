@description('Name of an existing Container Apps environment in this resource group')
param environmentName string
@description('Public immutable image reference for the Tideway container')
param image string
param appName string = 'tideway-demo'

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' existing = {
  name: environmentName
}

resource demo 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: environment.location
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        allowInsecure: false
        targetPort: 8000
        transport: 'auto'
      }
    }
    template: {
      containers: [
        {
          name: 'dashboard'
          image: image
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 1
      }
    }
  }
}

output url string = 'https://${demo.properties.configuration.ingress.fqdn}'
